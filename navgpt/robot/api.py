"""Single-task Go2 HTTP service; stop/cancel never wait behind a motion lease."""
import base64
from collections import OrderedDict
from dataclasses import asdict
from io import BytesIO
import json
import logging
import math
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
import tempfile
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from navgpt.planner.tools.frame_store import save_frame, read_frame
import time

from PIL import Image

from . import tool_names
from .policy import NAVIGATION_FAILURE_LIMIT
from .feedback import motion_summary
from .config import config_digest, sdk_status_ready
from .places import Places, compact_trajectory, xy, distance
from .sensors import OdometryNotReady, RGBDNotReady


logger = logging.getLogger(__name__)


class Robot:
    def __init__(self, controller, sensors, vla=None, diagnostics_dir=None):
        self.controller, self.sensors = controller, sensors
        self.vla = vla
        self.places = Places(controller.cfg)
        controller.places = self.places
        sensors.odometry_listener = self._record_pose
        sensors.invalid_listener = self.places.invalidate
        self.task_lock = threading.Lock()
        self.task_id = None
        self.task_ids = set()
        self.active_calls = 0
        self.task_success = None
        self.navigation_failures = 0
        self.no_progress_baseline = controller.no_progress_count
        self.turn_capture_start = 0
        self.evidence = OrderedDict()
        self.pinned_evidence = {}
        self.next_observation = 0
        self.window_frames = controller.cfg.get("observation_window_frames", 16)
        self.actions = OrderedDict()
        self.action_lock = threading.Lock()
        self.next_action = 0
        self.evidence_lock = threading.Lock()
        self.evidence_directory = tempfile.TemporaryDirectory(prefix='navgpt-go2-evidence-')
        self.diagnostics_dir = Path(diagnostics_dir or self.evidence_directory.name)
        self.diagnostics_dir.mkdir(parents=True, exist_ok=True)
        self.journal_lock = threading.Lock()
        self.quit = threading.Event()
        self.monitor_owner = (None, self.places)
        self.monitor_requested = threading.Event()
        self.monitor_cache = None
        self.monitor_worker = threading.Thread(target=self._build_monitor_map, daemon=True)
        self.monitor_worker.start()
        self.watchdog = threading.Thread(target=self._watchdog, daemon=True)
        self.watchdog.start()

    def _watchdog(self):
        c = self.controller
        while not self.quit.wait(c.cfg['period_s']):
            with c.takeover_lock:
                failure = self.sensors.error or getattr(c.sdk, 'control_fault', None)
                if self.places.active and failure:
                    self.places.invalidate(failure)
                expired = (c.lease.locked() and
                           time.monotonic() - c.last_heartbeat > c.cfg['heartbeat_timeout_s'])
                stop = (self.places.error or expired) and not c.cancelled.is_set()
                if stop:
                    c.cancel_reason = c.cancel_reason or self.places.error or 'Planner heartbeat timeout'
                    c.cancelled.set()
            if stop:
                c.motion_stop(cancel=True)
            if c.cancelled.is_set():
                self.clear_recent_frames()

    def _build_monitor_map(self):
        while True:
            self.monitor_requested.wait()
            self.monitor_requested.clear()
            if self.quit.is_set():
                return
            owner = self.monitor_owner
            places = owner[1]
            cached = self.monitor_cache
            task_id = owner[0]
            revision = cached[1] if cached is not None and cached[0] == task_id else None
            try:
                snapshot = places.monitor_snapshot(revision)
            except Exception:
                logger.exception('Could not update the Go2 monitor place map')
            else:
                if snapshot is not None and owner is self.monitor_owner:
                    self.monitor_cache = (task_id, *snapshot)
            # Coalesce requests so concurrent viewers do not multiply graph work.
            if self.quit.wait(1.0):
                return

    def _record_pose(self, pose):
        if not self.places.active:
            return
        self.places.append(pose)

    def _sync_places(self):
        if self.sensors.error:
            self.places.invalidate(self.sensors.error)
        _, pose = self.sensors.snapshot()
        if pose is not None:
            self.places.append(pose,allow_old=True)

    def annotate_node(self, inputs):
        c=self.controller
        if set(inputs)-{'name','caption','place','clause'} or 'name' not in inputs:
            raise ValueError('annotate_node requires name and optional caption/place/clause')
        if not c.lease.acquire(blocking=False):
            return dict(status='busy',reason='another motion is active')
        try:
            if c.cancelled.is_set() or c.locked or c.ended:
                raise RuntimeError('task cancelled, ended or locked')
            deadline=time.monotonic()+c.cfg['frame_timeout_s']
            stable=None
            samples=set()
            while True:
                if c.cancelled.is_set() or c.locked or c.ended:
                    raise InterruptedError(c.takeover_reason or 'task cancelled')
                state=c.sdk.snapshot()
                now=time.monotonic()
                sampled=state.get('sampled_monotonic',state['received']) if state else None
                if not state or not 0<=now-sampled<=c.cfg['max_age_s'] or not sdk_status_ready(state, c.cfg):
                    raise RuntimeError('SDK feedback unavailable or stale')
                velocities=[*state['velocity'],state['yaw_speed']]
                quiet=(all(math.isfinite(v) for v in velocities) and
                       max(abs(v) for v in state['velocity'])<=c.cfg['stop_velocity_mps'] and
                       abs(state['yaw_speed'])<=c.cfg['stop_yaw_rps'])
                if quiet:
                    stable=stable or now
                    samples.add(sampled)
                    if len(samples)>=2 and now-stable>=c.cfg['stop_hold_s']:
                        break
                else:
                    stable=None
                    samples.clear()
                if now>=deadline:
                    raise RuntimeError('robot is not confirmed stationary for annotation')
                c.cancelled.wait(c.cfg['period_s'])
            _,pose=self.sensors.snapshot()
            if self.sensors.error or pose is None or not 0<=time.monotonic()-pose.received<=c.cfg['max_age_s']:
                raise RuntimeError('continuous odometry unavailable or stale')
            self._sync_places()
            if c.cancelled.is_set() or c.locked or c.ended:
                raise InterruptedError(c.takeover_reason or 'task cancelled')
            out=self.places.annotate(pose,**inputs)
            # Capture a current paired reference while stationary, then pin it.
            self.observe_forward(require_pose=True, deadline=deadline)
            # Prefer the most recent existing image at the actual naming pose.
            with self.evidence_lock:
                matches=[i for i,e in {**self.pinned_evidence, **self.evidence}.items() if
                         e['metadata'].get('paired_pose') and
                         e['metadata']['paired_pose']['frame_id']==pose.frame_id and
                         abs(e['metadata']['sampled_monotonic']-pose.received)<=c.cfg['max_age_s'] and
                         distance([e['metadata']['paired_pose']['x'],e['metadata']['paired_pose']['y']],out['anchor'])<=c.cfg['position_tolerance_m']]
            chosen = max(matches) if matches else None
            self.places.set_label_frame(out['recorded_place'], chosen)
            if chosen is not None:
                with self.evidence_lock:
                    self.pinned_evidence[chosen] = self.evidence.get(chosen) or self.pinned_evidence[chosen]
            return dict(status=out['status'], recorded_place=out['recorded_place'], name=inputs['name'].strip()[:60])
        finally:
            c.lease.release()

    def navigate_to_node(self, target, *, include_observation=True):
        start=len(self.places.snapshot()[0])-1
        def plan():
            self._sync_places()
            return self.places.plan(target)
        out=self.controller.follow_path(plan)
        self._sync_places()
        path=self.places.snapshot()[0]
        if 'retraced_m' in out and start>=0:
            out['retraced_m']=sum(distance(xy(a),xy(b)) for a,b in zip(path[start:],path[start+1:]))
        return self.attach_observation(out) if include_observation else out

    def observe_forward(self, after=None, require_pose=False, deadline=None, *, remember=True):
        frame_deadline = time.monotonic() + self.controller.cfg['frame_timeout_s']
        if deadline is not None:
            frame_deadline = min(frame_deadline, deadline)
        no_frame = ('no fresh post-stop frame with the required pose pairing'
                    if require_pose else 'no fresh post-stop frame')
        while True:
            try:
                frame, pose = self.sensors.fresh(self.controller.cfg['max_age_s'], require_pose=require_pose)
            except (RGBDNotReady, OdometryNotReady) as exc:
                if isinstance(exc, OdometryNotReady) and not self.controller.wait_for_ssh_pose:
                    raise
                waiting_reason = str(exc)
            else:
                paired = self.sensors.pair(frame)
                if (after is None or (frame.sampled_monotonic if frame.sampled_monotonic is not None else frame.received) > after) and (not require_pose or paired is not None):
                    break
                waiting_reason = no_frame
            if self.controller.cancelled.is_set():
                raise InterruptedError('capture cancelled')
            if self.controller.superseded.is_set() and (require_pose or deadline is not None):
                raise InterruptedError('superseded by a newer navigate_relative request')
            remaining = frame_deadline - time.monotonic()
            if remaining <= 0:
                raise RGBDNotReady(waiting_reason)
            self.controller.cancelled.wait(min(remaining, self.controller.cfg['period_s']))
        out = BytesIO()
        Image.fromarray(frame.rgb).save(out, format='PNG')
        state = self.controller.sdk.snapshot()
        now = time.monotonic()
        heading = state['rpy'][2] if state and now - state['received'] <= self.controller.cfg['max_age_s'] else None
        observation = dict(heading_rad=heading,
                    capabilities=dict(forward_clearance='forward_clearance' in self.controller.cfg,
                                      max_lateral_distance_m=self.controller.cfg.get('max_lateral_distance_m', .30)),
                    heading_source='SDK IMU reception-time context', sampled_ms=frame.sampled_ms,
                    time_domain=frame.time_domain, received_monotonic=frame.received,
                    intrinsics=frame.intrinsics, camera_to_body=frame.camera_to_body.tolist(),
                    # This is reception-time context, not a device-time synchronized pose.
                    pose_context=asdict(pose) if pose else None,
                    pose_context_fresh=bool(pose and now - pose.received <= self.controller.cfg['max_age_s']),
                    sampled_monotonic=frame.sampled_monotonic, depth_sampled_monotonic=frame.depth_sampled_monotonic, clock_error_s=frame.clock_error_s,
                    paired_pose=asdict(paired[0]) if paired else None,
                    pose_pairing=paired[1] if paired else 'unavailable',
                    pose_pair_max_error_s=paired[2] if paired else None)
        self._sync_places()
        if remember and not self.controller.cancelled.is_set():
            with self.evidence_lock:
                previous = next(reversed(self.evidence.values()), None)
                same = (previous is not None and all(previous['metadata'].get(k) == observation.get(k)
                                                     for k in ('sampled_ms', 'time_domain', 'sampled_monotonic')))
                node_id = previous['metadata']['observation_id'] if same else self.next_observation
                observation['observation_id'] = node_id
                if same:
                    previous['metadata'] = observation
                else:
                    self.next_observation += 1
                    location = Path(self.evidence_directory.name) / f'{node_id}.png'
                    save_frame(location, out.getvalue())
                    self.evidence[node_id] = dict(metadata=observation, location=location)
                observation['node_id'] = self.places.associate(observation.get('paired_pose'), node_id)
                self._retain_place_frames()
                while len(self.evidence) > self.window_frames:
                    expired, record = self.evidence.popitem(last=False)
                    if expired not in self.pinned_evidence:
                        record['location'].unlink(missing_ok=True)
        else:
            observation.update(observation_id=None, node_id=None)
        observation['node_kind']='place'
        return dict(observation,rgb=base64.b64encode(out.getvalue()).decode(),historical=False)

    def observe_node(self, place=None, offset=0):
        listing=self.places.page(offset=offset, include_evidence=True)
        listing=self._navigation_state(listing)
        listing['places'] = self._available_place_images(listing['places'])
        for row in listing['places']:
            row.pop('observation_id', None)
        if place is None:
            return dict(listing,node_kind='place',historical=True)
        if type(place) is not int:
            raise ValueError('observe_node requires an integer place ID')
        label,index=self.places.evidence(place)
        if index is None:
            return dict(listing,status='failed',node_id=place,historical=True,reason='place has no recorded picture')
        with self.evidence_lock:
            record=self.evidence.get(index) or self.pinned_evidence.get(index)
            if record is None:
                return dict(status='failed', node_id=place, historical=True, reason='unpinned image expired from the sliding window')
            return dict(record['metadata'],node_id=place,node_kind='place',name=label.get('name'),
                        caption=label.get('caption',''),historical=True,
                        rgb=base64.b64encode(read_frame(record['location'])).decode())

    def planner_observation(self):
        """Read the latest fresh RGB-D cache without stopping or waiting for a new frame."""
        try:
            observation = self.observe_forward(deadline=time.monotonic(), remember=not self.controller.ended)
        except RuntimeError as exc:
            # Action/stop feedback must remain available while the camera is
            # stale. Never attach a stale image just to deliver these results.
            frame, _ = self.sensors.snapshot()
            now = time.monotonic()
            observation = dict(observation_available=False, observation_error=str(exc), historical=False,
                               frame_source_age_s=(now-frame.sampled_monotonic if frame and frame.sampled_monotonic is not None else None),
                               frame_receive_age_s=(now-frame.received if frame else None),
                               rgbd_last_rejection=self.sensors.rgbd_rejection)
        return self.observation_state(observation)

    def observation_state(self, observation):
        c = self.controller
        _, current = self.sensors.snapshot()
        pose = observation.get('paired_pose') or (observation.get('pose_context') if observation.get('pose_context_fresh') else None)
        if pose is None and current and 0 <= time.monotonic()-current.received <= c.cfg['max_age_s']:
            pose = asdict(current)
        with self.action_lock:
            records = list(self.actions.values())
            actions = [dict(record) for record in records if record['status'] == 'running' or record in records[-4:]]
        observation.update(pose=pose, motion_active=c.lease.locked(), ended=c.ended,
                           cancelled=c.cancelled.is_set(), actions=actions,
                           observation_window_frames=self.window_frames)
        with self.evidence_lock:
            observation['window_observation_ids'] = list(self.evidence)
            observation['pinned_observation_ids'] = list(self.pinned_evidence)
        if 'stop_command_sent' in c.last_stop:
            observation['stop'] = dict(c.last_stop)
        with self.places.lock:
            start = self.places.path[0] if self.places.path else None
            anchor = self.places.labels.get(0, {}).get('anchor')
            error = self.places.error
        if (start and current and not error and current.frame_id == start.frame_id
                and 0 <= time.monotonic() - current.received <= c.cfg['max_age_s']):
            distance_m = distance([current.x, current.y], anchor or [start.x, start.y])
            tolerance = self.places.arrival_tolerance(0)
            observation.update(start_distance_m=distance_m, start_arrival_tolerance_m=tolerance,
                               at_start=distance_m <= tolerance)
        return observation

    def monitor(self, task_id, image=True, turn_cursor=None):
        """Read cached sensors and task memory without capture, heartbeat or motion."""
        owner = self.monitor_owner
        if not task_id or task_id != owner[0]:
            raise ValueError('task ownership mismatch')
        self.monitor_requested.set()
        c = self.controller
        # These are independent preview values. A navigation annotation can hold
        # the path lock while a pose callback is waiting to append its sample.
        frame, pose = self.sensors.frame, self.sensors.pose
        cached = self.monitor_cache
        now = time.monotonic()
        if cached is not None and cached[0] == task_id:
            _, _, sampled, map_data = cached
            map_age = now - sampled
        else:
            map_data = dict(trajectory=[], places=[], nearest_place=None, you_are_at_xy=None,
                            navigation_valid=False, place_error=None, coordinate_frame='odom', frame_id=None)
            map_age = None
        place_error = owner[1].error
        # Cached graph associations can outlive their image files. Copy rows so
        # availability never mutates the background graph's cached listing.
        map_data = dict(map_data, places=self._available_place_images(map_data['places']))
        if place_error and place_error != map_data['place_error']:
            map_data = dict(map_data, navigation_valid=False, place_error=place_error,
                            places=[dict(p, route=None, route_m=None) for p in map_data['places']])
        map_data = self._navigation_state(map_data)
        stamp = (frame.sampled_monotonic if frame.sampled_monotonic is not None else frame.received) if frame else None
        moves = c.moves
        result = dict(task_id=task_id, observed_at=time.time(), place_map_age_s=map_age,
                      last_move=dict(moves[-1]) if moves else None,
                      pose=asdict(pose) if pose else None,
                      pose_age_s=now-pose.received if pose else None,
                      frame_age_s=now-stamp if stamp is not None else None,
                      frame_received=frame.received if frame else None,
                      max_age_s=c.cfg['max_age_s'], motion_active=c.lease.locked(),
                      ended=c.ended, cancelled=c.cancelled.is_set(), locked=c.locked,
                      takeover_reason=c.takeover_reason,
                      sensor_error=self.sensors.error,
                      stop=c.last_stop, **map_data)
        battery_snapshot = getattr(c.sdk, 'battery_snapshot', None)
        result.update(battery_snapshot() if battery_snapshot else
                      dict(battery_percent=None, battery_age_s=None))
        if c.cfg.get('turn_diagnostics', False):
            remote_received = getattr(c.sdk, 'remote_received', None)
            control_received = getattr(c.sdk, 'control_received', None)
            result['turn_diagnostics_status'] = dict(
                sdk_error=getattr(c.sdk, 'fault', None),
                control_fault=getattr(c.sdk, 'control_fault', None),
                takeover_reason=c.takeover_reason,
                remote_feedback_age_s=now-remote_received if remote_received is not None else None,
                control_feedback_age_s=now-control_received if control_received is not None else None,
            )
            capture_since = getattr(c.sdk, 'capture_since', None)
            if turn_cursor is not None and capture_since is not None:
                result['turn_capture'] = capture_since(max(self.turn_capture_start, turn_cursor))
        if image and frame is not None:
            try:
                out = BytesIO()
                Image.fromarray(frame.rgb).save(out, format='JPEG', quality=80)
                result['rgb'] = base64.b64encode(out.getvalue()).decode()
            except Exception as exc:
                result['image_error'] = str(exc)
        return result

    def monitor_keyframe(self, task_id, observation_id):
        if not task_id or task_id != self.task_id:
            raise ValueError('task ownership mismatch')
        with self.evidence_lock:
            record = self.pinned_evidence.get(observation_id) or self.evidence.get(observation_id)
            if record is None:
                raise ValueError('unknown or expired observation')
            return read_frame(record['location'])

    def health(self):
        c = self.controller
        rgbd_retryable = False
        try:
            self.sensors.fresh(c.cfg['max_age_s'], require_pose=False)
            rgbd, reason = True, None
        except RuntimeError as exc:
            rgbd, reason = False, str(exc)
            rgbd_retryable = isinstance(exc, RGBDNotReady)
        frame, pose = self.sensors.snapshot()
        state = c.sdk.snapshot()
        now = time.monotonic()
        odometry = bool(pose and 0 <= now-pose.received <= c.cfg['max_age_s'] and not self.sensors.error)
        sdk = bool(state and 0 <= now-state.get('sampled_monotonic', state['received']) <= c.cfg['max_age_s'] and sdk_status_ready(state, c.cfg))
        paired = self.sensors.pair(frame) if frame is not None and rgbd and odometry else None
        tools = tool_names(c.cfg.get('vla_enabled', False))
        remote_ready = c.sdk.remote_ready() if hasattr(c.sdk, 'remote_ready') else False
        required_remote = c.cfg.get('require_remote_feedback', True)
        control_error = None
        if hasattr(c.sdk, 'control_unavailable_reason'):
            control_error = c.sdk.control_unavailable_reason()
            control_ready = control_error is None
        else:
            control_ready = (c.sdk.control_ready() if hasattr(c.sdk, 'control_ready')
                             else not required_remote or remote_ready)
        return dict(control_ready=control_ready, require_remote_feedback=required_remote,
                    control_error=control_error, remote_error=getattr(c.sdk, 'remote_error', None),
                    place_navigation_valid=self.places.active and not bool(self.places.error) and
                                           not (c.cancelled.is_set() or c.locked or c.ended),
                    place_error=self.places.error, remote_ready=remote_ready, takeover_reason=c.takeover_reason, name='go2', platform='go2', config_digest=config_digest(c.cfg), functions=['go2__' + t for t in tools] +
                    ['go2__start_action', 'go2__planner_observation', 'go2__confirm_stop', 'go2__heartbeat', 'go2__update_odometry',
                     'go2__task_state', 'go2__begin_task', 'go2__manual_takeover', 'go2__resume_task'],
                    tools=list(tools), pose_pair_ready=paired is not None,
                    pose_pair_max_error_s=paired[2] if paired else None,
                    rgbd_age_s=now-frame.sampled_monotonic if frame and frame.sampled_monotonic is not None else None,
                    odometry_age_s=now-pose.received if pose else None,
                    sdk_age_s=now-state.get('sampled_monotonic', state['received']) if state else None,
                    odometry_source=c.cfg.get('odometry_source', 'external'),
                    transport=c.cfg.get('transport', 'dds'), sdk_error=getattr(c.sdk, 'fault', None),
                    ssh_pose_rejection=getattr(c.sdk, 'pose_rejection', None),
                    vla_enabled=c.cfg.get('vla_enabled', False),
                    vla_url=self.vla.url if self.vla else None,
                    rgbd_ready=rgbd, rgbd_retryable=rgbd_retryable,
                    rgbd_wait_timeout_s=c.cfg['frame_timeout_s'],
                    rgbd_last_rejection=self.sensors.rgbd_rejection if rgbd_retryable else None,
                    odometry_ready=odometry,
                    sdk_ready=sdk, motion_ready=rgbd and odometry and sdk and control_ready and not
                    (c.locked or c.cancelled.is_set() or c.ended), slam=False,
                    locked=c.locked, ended=c.ended, cancelled=c.cancelled.is_set(),
                    task_claimed=self.task_id is not None, sensor_error=reason, stop=c.last_stop)

    def call(self, fn, inputs, *, include_observation=True):
        if fn in ('go2__manual_takeover', 'go2__begin_task', 'go2__resume_task',
                  'go2__heartbeat', 'go2__update_odometry', 'go2__task_state'):
            return self._call(fn, inputs)
        with self.task_lock:
            if self.task_id is None or inputs.get('task_id') != self.task_id:
                raise ValueError('task ownership required')
            if self.controller.takeover_reason:
                reason = self.controller.takeover_reason
                paused = dict(status='cancelled', reason=reason, takeover_reason=reason)
                if fn == 'go2__terminate_episode':
                    paused.update(self.controller.last_stop, ended=False,
                                  task_no_progress_count=self.controller.no_progress_count - self.no_progress_baseline)
                return paused
            self.active_calls += 1
        try:
            no_progress_before = self.controller.no_progress_count
            result = self._call(fn, inputs, include_observation=include_observation)
            if fn in ('go2__navigate_relative', 'go2__navigate_to_node',
                      'go2__scan_surroundings', 'go2__navigate_by_instruction'):
                result['no_progress_count'] = self.controller.no_progress_count - no_progress_before
                self._navigation_result(result)
                raw = {key: result[key] for key in ('status', 'reason', 'moves', 'trajectory', 'predictions',
                                                     'planned_trajectory', 'target_xy', 'next_waypoint',
                                                     'final_pose', 'stop_confirmed', 'stop_reason') if key in result}
                raw.update(tool=fn, task_id=self.task_id, recorded_at=time.time())
                try:
                    with self.journal_lock, (self.diagnostics_dir / f'motion_{self.task_id}.jsonl').open('a') as journal:
                        journal.write(json.dumps(raw, allow_nan=False) + '\n')
                except OSError:
                    logger.exception('Could not archive Go2 motion feedback')
                result = motion_summary(result)
            return result
        finally:
            with self.task_lock:
                self.active_calls -= 1

    def _navigation_state(self, state):
        """Revoking an instruction disables motion without corrupting the map."""
        c = self.controller
        if c.cancelled.is_set() or c.locked or c.ended:
            return dict(state, navigation_valid=False,
                        place_error=state.get('place_error') or c.takeover_reason or
                                    c.cancel_reason or 'task cancelled or ended',
                        places=[dict(p, route=None, route_m=None) for p in state['places']])
        return state

    def _available_place_images(self, places):
        with self.evidence_lock:
            records = {**self.evidence, **self.pinned_evidence}
            return [dict(p, has_image=bool(
                (record := records.get(p.get('observation_id'))) and record['location'].is_file()))
                for p in places]

    def _retain_place_frames(self):
        """Called under evidence_lock before evicting the ordinary RGB window."""
        with self.places.lock:
            retained = {frame['index'] for frame in self.places.frames.values()}
            retained.update(label['frame'] for label in self.places.labels.values()
                            if label.get('frame') is not None)
        for index in retained:
            if index in self.evidence:
                self.pinned_evidence[index] = self.evidence[index]
        for index in list(self.pinned_evidence):
            if index not in retained:
                record = self.pinned_evidence.pop(index)
                if index not in self.evidence:
                    record['location'].unlink(missing_ok=True)

    def clear_recent_frames(self):
        with self.evidence_lock:
            for index, record in self.evidence.items():
                if index not in self.pinned_evidence:
                    record['location'].unlink(missing_ok=True)
            self.evidence.clear()

    @staticmethod
    def action_feedback(value):
        """Keep final measured feedback, never retain duplicate image payloads in jobs."""
        if isinstance(value, dict):
            return {key: Robot.action_feedback(item) for key, item in value.items()
                    if key not in ('rgb', 'moves', 'predictions', 'observation', 'intrinsics', 'camera_to_body')}
        if isinstance(value, list):
            return [Robot.action_feedback(item) for item in value]
        return value

    def start_action(self, name, arguments, task_id):
        allowed = ('navigate_relative', 'navigate_to_node', 'scan_surroundings', 'navigate_by_instruction')
        if name not in allowed or not isinstance(arguments, dict) or 'task_id' in arguments:
            raise ValueError('invalid asynchronous motion action')
        stop_only = (name == 'navigate_relative' and arguments.get('turn_deg') == 0
                     and arguments.get('distance_m') == 0 and arguments.get('lateral_m', 0) == 0)
        if not stop_only:
            try:
                self.sensors.fresh(self.controller.cfg['max_age_s'], require_pose=False)
            except RuntimeError as exc:
                return dict(status='waiting', waiting_for_observation=True,
                            observation_error=str(exc), reason='remain stopped until fresh camera feedback returns')
        with self.action_lock:
            active = next((v for v in self.actions.values() if v['status'] == 'running'), None)
            if name != 'navigate_relative' and active:
                return dict(status='busy', action_id=active['action_id'], tool=active['tool'],
                            reason='scan is still running; continue waiting for completion in automatic observations; '
                                   'do not repeat the scan or send a zero-distance navigate_relative to wait'
                            if active['tool'] == 'scan_surroundings' else
                                   'action is still running; continue waiting for completion in automatic observations')
            self.next_action += 1
            identity = self.next_action
            record = dict(action_id=identity, tool=name, status='running', inputs=arguments,
                          started_monotonic=time.monotonic())
            self.actions[identity] = record
            # Bound completed telemetry independently of the image window.
            for key in list(self.actions):
                if len(self.actions) <= 16:
                    break
                if self.actions[key]['status'] != 'running':
                    del self.actions[key]
        def run():
            try:
                result = self.call('go2__' + name, dict(arguments, task_id=task_id), include_observation=False)
            except Exception as exc:
                result = dict(status='failed', reason=str(exc))
            if name == 'scan_surroundings' and result.get('final_pose'):
                final = result['final_pose']
                for index, view in enumerate(result.get('frames', []), 1):
                    paired = view.get('paired_pose')
                    view['view_index'] = index
                    if paired and paired.get('frame_id') == final.get('frame_id'):
                        delta = paired['yaw'] - final['yaw']
                        view['turn_deg'] = math.degrees(math.atan2(math.sin(delta), math.cos(delta)))
            feedback = self.action_feedback(result)
            with self.action_lock:
                record.update(status=result.get('status', 'failed'), result=feedback,
                              finished_monotonic=time.monotonic())
        threading.Thread(target=run, name=f'go2-action-{identity}', daemon=True).start()
        return dict(status='running', action_id=identity, tool=name,
                    reason='scan runs asynchronously; continue waiting for completion in automatic observations; '
                           'do not repeat the scan or send a zero-distance navigate_relative to wait'
                    if name == 'scan_surroundings' else
                           'action runs asynchronously; measured results arrive in automatic observations')

    def _navigation_result(self, result):
        with self.task_lock:
            if result.get('waiting_for_observation'):
                return
            status = result.get('status')
            if status == 'succeeded':
                self.navigation_failures = 0
            elif status in ('failed', 'blocked', 'partial'):
                self.navigation_failures += 1
            else:
                return
            result['consecutive_navigation_failures'] = self.navigation_failures
            if self.navigation_failures >= NAVIGATION_FAILURE_LIMIT and not self.controller.cancelled.is_set():
                result['failure_limit_reached'] = True
                result['failure_limit_reason'] = 'five consecutive navigation tool failures'
                result.update(self.controller.terminate())
                self.task_success = False
                result['success'] = False

    def _call(self, fn, inputs, *, include_observation=True):
        c = self.controller
        inputs = dict(inputs)
        task_id = inputs.pop('task_id', None)
        if fn == 'go2__manual_takeover':
            source = inputs.get('source')
            if set(inputs) != {'source'} or not isinstance(source, str) or not 1 <= len(source.strip()) <= 128:
                raise ValueError('manual takeover requires a source string of 1..128 characters')
            c.manual_takeover('manual takeover: ' + source)
            return dict(cancelled=c.cancelled.is_set(), locked=c.locked, reason=c.takeover_reason)
        if fn == 'go2__begin_task':
            with self.task_lock:
                if not isinstance(task_id, str) or not task_id:
                    raise ValueError('begin_task requires a task_id')
                # Claim a paused startup only on an explicit instruction. Recovery
                # still goes through resume_task's stop and neutral-input checks.
                paused = inputs.get('accept_takeover') is True and bool(c.takeover_reason)
                if self.task_id is not None or c.ended or ((c.locked or c.cancelled.is_set()) and not paused):
                    raise ValueError('service already claimed, ended, cancelled or locked')
                capture_since = getattr(c.sdk, 'capture_since', None)
                if c.cfg.get('turn_diagnostics', False) and capture_since is not None:
                    self.turn_capture_start = capture_since(None)['next_cursor']
                self.task_id = task_id
                self.no_progress_baseline = c.no_progress_count
                self.task_ids.add(task_id)
                with self.sensors.lock:
                    pose=self.sensors.pose
                    if pose is not None and not 0<=time.monotonic()-pose.received<=c.cfg['max_age_s']:
                        pose=None
                    self.places.begin(pose)
                self.monitor_owner = (task_id, self.places)
                c.heartbeat()
            return dict(accepted=True, takeover_reason=c.takeover_reason)
        if fn == 'go2__resume_task':
            new_task_id = inputs.get('new_task_id')
            if (set(inputs) != {'new_task_id'} or not isinstance(new_task_id, str)
                    or not 0 < len(new_task_id) <= 128):
                raise ValueError('resume_task requires a distinct new_task_id')
            with self.task_lock:
                if self.task_id is None or self.task_id != task_id:
                    raise ValueError('task ownership required')
                if new_task_id in self.task_ids:
                    raise ValueError('new_task_id must not reuse a previous task owner')
                if self.active_calls:
                    raise RuntimeError('waiting for previous tool calls to finish')
                self.sensors.fresh(c.cfg['max_age_s'], require_frame=True)
                self._sync_places()
                self.places.require_valid()

                def reset_task():
                    self._sync_places()
                    self.places.require_valid()
                    self.clear_recent_frames()
                    with self.action_lock:
                        self.actions.clear()
                    # The session map, reference frame, labels and pinned RGB
                    # survive instruction ownership changes. VLA wp references
                    # still belong only to the last rollout of this instruction.
                    with self.places.lock:
                        self.places.waypoints.clear()
                    self.task_id = new_task_id
                    self.monitor_owner = (new_task_id, self.places)
                    self.task_ids.add(new_task_id)
                    self.task_success = None
                    self.navigation_failures = 0
                    self.no_progress_baseline = c.no_progress_count
                    c.moves, c.trace = [], []

                c.rearm(reset_task)
            return dict(accepted=True)
        if fn == 'go2__start_action':
            if set(inputs) != {'name', 'arguments'}:
                raise ValueError('start_action requires name and arguments')
            return self.start_action(inputs['name'], inputs['arguments'], task_id)
        if fn == 'go2__annotate_node':
            return self.annotate_node(inputs)
        if fn == 'go2__navigate_to_node':
            if set(inputs)!={'target'}:
                raise ValueError('navigate_to_node requires target')
            return self.navigate_to_node(inputs['target'], include_observation=include_observation)
        if fn == 'go2__confirm_stop':
            if inputs:
                raise ValueError('confirm_stop accepts no parameters')
            rejected = c._acquire_relative_motion()
            if rejected is not None:
                return rejected
            try:
                return c.stop()
            finally:
                c.lease.release()
        if fn == 'go2__planner_observation':
            if inputs:
                raise ValueError('planner_observation accepts no parameters')
            return self.planner_observation()
        if fn == 'go2__observe_node':
            if set(inputs) - {'place', 'offset'}:
                raise ValueError('observe_node accepts only an optional place ID')
            return self.observe_node(inputs.get('place'), inputs.get('offset', 0))
        if fn == 'go2__navigate_by_instruction':
            if not self.vla or not c.cfg.get('vla_enabled', False):
                raise ValueError('Go2 VLA bridge is disabled')
            if set(inputs) != {'instruction'}:
                raise ValueError('instruction is required')
            deadline = time.monotonic() + c.cfg['vla_call_timeout_s']
            result = self.vla.run(inputs['instruction'], task_id, self.observe_forward)
            return self.attach_observation(result, deadline=deadline) if include_observation else result
        if fn == 'go2__navigate_relative':
            result = self.navigate_relative(inputs)
            return self.attach_observation(result) if include_observation else result
        if fn == 'go2__scan_surroundings':
            if set(inputs) != {'turn_deg'}:
                raise ValueError('scan_surroundings requires turn_deg')
            result = c.execute(turn_deg=inputs['turn_deg'], scan=True,
                               capture=self.observe_forward if include_observation else None)
            return self.attach_observation(result) if include_observation else result
        if fn == 'go2__cancel_motion':
            return dict(status='cancelled', **c.motion_stop(cancel=True, cancel_reason='cancel_motion requested'))
        if fn == 'go2__terminate_episode':
            if inputs.get('where', 'here') != 'here':
                raise ValueError('only termination at here is supported')
            success = inputs.get('success')
            if set(inputs) - {'where', 'success'} or (success is not None and type(success) is not bool):
                raise ValueError('terminate_episode accepts where and an optional success boolean')
            with self.task_lock:
                was_ended = c.ended
                result = c.terminate()
                result['task_no_progress_count'] = c.no_progress_count - self.no_progress_baseline
                if result['ended'] and not was_ended:
                    self.task_success = success
                if self.task_success is not None:
                    result['success'] = self.task_success
                if result['ended']:
                    self.clear_recent_frames()
                return result
        if fn == 'go2__heartbeat':
            with self.task_lock:
                if self.task_id is None or task_id != self.task_id:
                    raise ValueError('task ownership required')
                c.heartbeat()
                cancelled = c.cancelled.is_set()
                return dict(ended=c.ended, cancelled=cancelled, takeover_reason=c.takeover_reason,
                            cancel_reason=(c.cancel_reason or self.places.error) if cancelled else None,
                            control_fault=getattr(c.sdk, 'control_fault', None))
        if fn == 'go2__update_odometry':
            if c.cfg.get('odometry_source', 'external') != 'external' or set(inputs) - {'x', 'y', 'yaw', 'frame_id', 'sampled_monotonic', 'valid'}:
                raise ValueError('external odometry input is disabled or contains unsupported fields')
            self.sensors.update_odometry(**inputs)
            return dict(accepted=True)
        if fn == 'go2__task_state':
            return self.health()
        raise ValueError('unsupported Go2 function: ' + fn)

    def attach_observation(self, result, deadline=None):
        self._sync_places()
        if self.controller.ended or result.get('status') == 'cancelled':
            return result
        try:
            observation = self.observe_forward(after=time.monotonic(), deadline=deadline)
            result['observation'] = self.observation_state(observation)
        except Exception as exc:
            result['observation_error'] = str(exc)
        return result

    def navigate_relative(self, inputs):
        required = {'turn_deg', 'distance_m'}
        if not required <= inputs.keys() or inputs.keys() - required - {'lateral_m'}:
            raise ValueError('navigate_relative requires turn_deg and distance_m, with optional lateral_m')
        return self.controller.execute(turn_deg=inputs['turn_deg'], distance_m=inputs['distance_m'],
                                       lateral_m=inputs.get('lateral_m', 0.))

    def close(self):
        self.quit.set()
        self.monitor_requested.set()
        self.controller.stop(cancel=True)
        self.watchdog.join(timeout=2)
        self.monitor_worker.join(timeout=2)
        with self.sensors.lock:
            self.sensors.odometry_listener=None
            self.sensors.invalid_listener=None
        self.evidence_directory.cleanup()


def make_server(robot, host, port):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, payload, code=200):
            data = json.dumps(payload, allow_nan=False).encode()
            self.send_bytes(data, 'application/json', code)

        def send_bytes(self, data, content_type, code=200):
            self.send_response(code)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            url = urlsplit(self.path)
            if url.path == '/health':
                self.send(robot.health())
            elif url.path == '/monitor':
                query = parse_qs(url.query)
                try:
                    cursor = int(query['turn_cursor'][0]) if 'turn_cursor' in query else None
                    self.send(robot.monitor(query.get('task_id', [''])[0],
                                            image=query.get('image', ['1'])[0] != '0',
                                            turn_cursor=cursor))
                except ValueError as exc:
                    self.send({'error': str(exc)}, 409)
            elif url.path == '/monitor/keyframe':
                query = parse_qs(url.query)
                try:
                    observation_id = int(query.get('observation_id', [''])[0])
                    frame = robot.monitor_keyframe(query.get('task_id', [''])[0], observation_id)
                except (ValueError, OSError):
                    self.send({'error': 'keyframe unavailable'}, 404)
                else:
                    self.send_bytes(frame, 'image/png')
            else:
                self.send({'error': 'not found'}, 404)

        def do_POST(self):
            if not self.path.startswith('/call/'):
                self.send({'error': 'not found'}, 404)
                return
            try:
                length = int(self.headers.get('Content-Length', 0))
                if length <= 0 or length > 65536:
                    raise ValueError('invalid request length')
                body = json.loads(self.rfile.read(length))
                inputs = body.get('inputs', {})
                if not isinstance(inputs, dict):
                    raise ValueError('inputs must be a mapping')
                self.send({'outputs': robot.call(self.path[6:], inputs)})
            except (ValueError, TypeError) as exc:
                self.send({'error': str(exc)}, 400)
            except Exception as exc:
                self.send({'error': str(exc)}, 503)
    return ThreadingHTTPServer((host, port), Handler)


def serve(robot, host, port):
    server = make_server(robot, host, port)
    try:
        server.serve_forever()
    finally:
        server.server_close()
