"""Unitree SDK adapter and one cancellable feedback controller."""
from dataclasses import asdict, replace
import math
import threading
import time

from . import MAX_LATERAL_DISTANCE_M
from .avoidance import AvoidanceMotion, MAX_LATERAL_SPEED_MPS, MAX_REVERSE_SPEED_MPS, MoveError
from .sensors import ClockMapper, OdometryNotReady, RGBDNotReady, SDKOdometry
from .config import sdk_status_ready
from .clearance import forward_clearance
from .policy import bounded_lock, move_timeout_s, stop_rpc_timeout_s, stop_budget_s
from .progress import TranslationStallDetector


def angle(value):
    return math.atan2(math.sin(value), math.cos(value))


def body_displacement(start, pose):
    dx, dy = pose.x - start.x, pose.y - start.y
    cos_yaw, sin_yaw = math.cos(start.yaw), math.sin(start.yaw)
    return dx * cos_yaw + dy * sin_yaw, -dx * sin_yaw + dy * cos_yaw


class TurnProgressTimeout(RuntimeError):
    """The measured heading stopped converging during a turn."""


class TranslationProgressTimeout(RuntimeError):
    """The measured displacement stopped progressing towards the target."""


class SDK:
    def _init_feedback(self, config, sensors):
        self.sensors = sensors
        self.cfg = config
        self.clock = ClockMapper(config.get('sdk_time_latency_bound_s', .02), config.get('clock_jump_s', .5))
        self.odometry = SDKOdometry(sensors, config) if sensors is not None and config.get('odometry_source', 'sdk') == 'sdk' else None
        self.fault = None
        self.control_fault = None
        self.takeover = threading.Event()
        self.takeover_reason = None
        self.takeover_handler = None
        self.remote_received = None
        self.remote_active = False
        self.remote_lock = threading.Lock()
        self.remote_error = None
        self.lock = threading.Lock()
        self.state = None
        self.battery = None

    def __init__(self, config, sensors=None):
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_
        self._init_feedback(config, sensors)
        ChannelFactoryInitialize(0, config['network_interface'])
        self.motion = AvoidanceMotion(config['rpc_timeout_s'], enable_on_startup=True)
        self.motion_lock = threading.Lock()
        self.subscriber = ChannelSubscriber(config['state_topic'], SportModeState_)
        self.subscriber.Init(self._state, 10)
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_
        self.battery_subscriber = None
        try:
            self.battery_subscriber = ChannelSubscriber('rt/lowstate', LowState_)
            self.battery_subscriber.Init(self._battery, 1)
        except Exception:
            if self.battery_subscriber:
                self.battery_subscriber.Close()
            self.battery_subscriber = None
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import WirelessController_
        self.remote_subscriber = None
        try:
            self.remote_subscriber = ChannelSubscriber(config['remote_topic'], WirelessController_)
            self.remote_subscriber.Init(self._remote, 10)
        except Exception as error:
            if self.remote_subscriber:
                self.remote_subscriber.Close()
            self.remote_subscriber = None
            if config.get('require_remote_feedback', True):
                raise
            self.remote_error = str(error)

    def _remote(self, state):
        try:
            axes = [float(getattr(state, key)) for key in ('lx', 'ly', 'rx', 'ry')]
            if not all(math.isfinite(v) and abs(v) <= 1.01 for v in axes):
                raise ValueError('invalid wireless controller axes')
            active = bool(int(state.keys) & self.cfg['remote_takeover_key_mask']) or any(
                abs(v) > self.cfg['remote_axis_deadzone'] for v in axes)
            reason = 'manual takeover: wireless controller input' if active else None
        except Exception as exc:
            reason = 'manual takeover: invalid wireless controller input: ' + str(exc)
        with self.remote_lock:
            self.remote_received = time.monotonic()
            self.remote_active = reason is not None
            if not reason or self.takeover.is_set():
                return
            self.takeover_reason = reason
            self.takeover.set()
        if self.takeover_handler:
            self.takeover_handler(reason)

    def rearm(self):
        with self.remote_lock:
            if self.fault or self.control_fault:
                raise RuntimeError(self.fault or self.control_fault)
            if self.remote_active:
                raise RuntimeError('last wireless input was active; release the controls until neutral feedback arrives')
            if self.cfg.get('require_remote_feedback', True) and not self.remote_ready():
                raise RuntimeError('required wireless feedback is stale or unavailable')
            self.takeover_reason = None
            self.takeover.clear()

    def remote_ready(self):
        return (self.remote_received is not None and
                0 <= time.monotonic()-self.remote_received <= self.cfg['remote_max_age_s'])

    def control_unavailable_reason(self):
        if self.fault:
            return 'SDK fault: ' + self.fault
        if self.control_fault:
            return self.control_fault
        if self.takeover.is_set():
            return self.takeover_reason or 'manual takeover'
        if self.cfg.get('require_remote_feedback', True) and not self.remote_ready():
            return 'required wireless feedback stale or unavailable'
        return None

    def control_ready(self):
        return self.control_unavailable_reason() is None

    def _state(self, state):
        received = time.monotonic()
        try:
            sampled = self.clock.map(float(state.stamp.sec) + float(state.stamp.nanosec)/1e9,
                                     received, 'go2-sport-state')
            if sampled is None:
                return
            if received-sampled > self.cfg['max_age_s']:
                raise RuntimeError('SDK source sample is stale')
            item = dict(received=received, sampled_monotonic=sampled, clock_error_s=self.clock.bound,
                        velocity=list(state.velocity), position=list(state.position),
                        mode=getattr(state, 'mode', None), gait_type=getattr(state, 'gait_type', None),
                        yaw_speed=float(state.yaw_speed), rpy=list(state.imu_state.rpy),
                        error_code=state.error_code, stamp=dict(sec=state.stamp.sec, nanosec=state.stamp.nanosec))
            if not all(math.isfinite(v) for v in (*item['position'], *item['rpy'], *item['velocity'], item['yaw_speed'])):
                raise RuntimeError('SDK feedback contains nonfinite data')
            if self.odometry:
                self.odometry.update(item)
            with self.lock:
                self.state = item
        except Exception as exc:
            self.fault = str(exc)
            if self.sensors:
                self.sensors.error = 'SDK feedback invalid: ' + str(exc)


    def _battery(self, state):
        self.update_battery(state.bms_state.soc, time.monotonic())

    def update_battery(self, percent, received):
        if (type(percent) in (int, float) and math.isfinite(percent)
                and 0 <= percent <= 100 and math.isfinite(received)):
            with self.lock:
                self.battery = (percent, received)

    def battery_snapshot(self):
        with self.lock:
            battery = self.battery
        if battery is None:
            return dict(battery_percent=None, battery_age_s=None)
        return dict(battery_percent=battery[0], battery_age_s=max(0., time.monotonic()-battery[1]))

    def snapshot(self):
        with self.lock:
            return self.state if self.fault is None else None

    def move(self, vx, yaw, *, vy=0.):
        with bounded_lock(self.motion_lock, move_timeout_s(self.cfg)):
            if not self.control_ready():
                raise RuntimeError('DDS motion unavailable')
            self.motion.start()
            if not self.control_ready():
                raise RuntimeError('DDS motion unavailable after acquiring avoidance control')
            return self.motion.move(vx, yaw, vy=vy)

    def stop(self):
        with bounded_lock(self.motion_lock, move_timeout_s(self.cfg)):
            return self.motion.stop()

    def close(self):
        try:
            self.stop()
        finally:
            if self.remote_subscriber:
                self.remote_subscriber.Close()
            if self.battery_subscriber:
                self.battery_subscriber.Close()
            self.subscriber.Close()


class Controller:
    def __init__(self, sdk, sensors, config):
        self.sdk, self.sensors, self.cfg = sdk, sensors, config
        self.lease = threading.Lock()
        self.commands = threading.Lock()
        self.relative_requests = threading.Lock()
        self.relative_revision = 0
        self.superseded = threading.Event()
        self.cancelled = threading.Event()
        self.cancel_reason = None
        self.locked = False
        self.ended = False
        self.completed = False
        self.last_heartbeat = time.monotonic()
        self.last_stop = {'stop_confirmed': False, 'reason': 'not yet stopped'}
        self.executed_turn = 0.0
        self.motion_count = 0
        self.no_progress_count = 0
        self.moves = []
        self.trace = []
        self.takeover_reason = None
        self.takeover_lock = threading.Lock()
        self.takeover_revision = 0
        self.takeover_stop = None
        self.places = None
        self.wait_for_ssh_pose = (config.get('transport') == 'ssh'
                                  and config.get('odometry_source', 'sdk') == 'sdk')
        self.feedback_pause_s = 0.0
        if hasattr(sdk, 'takeover_handler'):
            sdk.takeover_handler = self.manual_takeover
            if sdk.takeover.is_set():
                self.manual_takeover(sdk.takeover_reason)

    def manual_takeover(self, reason):
        with self.takeover_lock:
            completed = self.ended and self.completed and not self.locked
            if not (completed or self.takeover_reason) and (self.cancelled.is_set() or self.locked):
                return
            self.ended = self.completed = False
            self.takeover_revision += 1
            first = self.takeover_reason is None
            self.takeover_reason = reason
            self.cancelled.set()
            self.locked = True
            if first:
                self.last_stop = dict(stop_confirmed=False, reason='takeover stop in progress')
                self.takeover_stop = threading.Thread(target=self.stop, daemon=True)
                self.takeover_stop.start()

    def rearm(self, reset_task):
        # Called only after the previous task's tool calls have drained.
        with self.takeover_lock:
            can_restart = self.ended and self.completed and not self.locked
            if not (self.takeover_reason or can_restart) or self.lease.locked():
                raise RuntimeError('no suspended or completed task is ready for a new instruction')
            if self.takeover_stop is not None and self.takeover_stop.is_alive():
                raise RuntimeError('takeover stop is still in progress')
            revision = self.takeover_revision
        if not self.stop()['stop_confirmed']:
            raise RuntimeError(self.last_stop['reason'])
        self.sdk.rearm()
        with self.takeover_lock:
            if revision != self.takeover_revision or self.sdk.takeover.is_set():
                raise RuntimeError('manual takeover was triggered again')
            reset_task()
            self.takeover_reason = None
            self.locked = False
            self.ended = self.completed = False
            self.heartbeat()
            self.cancel_reason = None
            self.cancelled.clear()
            self.superseded.clear()

    def heartbeat(self):
        self.last_heartbeat = time.monotonic()

    def stop(self, cancel=False, pose_deadline=None, *, confirm=True, cancel_reason=None):
        if cancel:
            self.cancel_reason = self.cancel_reason or cancel_reason
            self.cancelled.set()
        # Cancellation precedes bounded command serialization.
        issued = time.monotonic()
        try:
            with bounded_lock(self.commands, move_timeout_s(self.cfg) + stop_rpc_timeout_s(self.cfg)):
                code = self.sdk.stop()
                if code != 0:
                    raise RuntimeError('Stop command failed: ' + str(code))
        except Exception as exc:
            self.locked = True
            self.last_stop = dict(stop_confirmed=False, stop_command_sent=False,
                                  reason='stop_unconfirmed: ' + str(exc))
            return self.last_stop
        if not confirm:
            self.last_stop = dict(stop_confirmed=None, stop_command_sent=True, reason=None)
            return self.last_stop
        # The feedback window starts after the stop RPC, not before its lock wait.
        issued = time.monotonic()
        deadline, stable_since = issued + self.cfg['stop_timeout_s'], None
        previous_sample, samples = None, 0
        while True:
            state = self.sdk.snapshot()
            now = time.monotonic()
            sampled = state.get('sampled_monotonic', state['received']) if state else None
            fresh = sampled is not None and issued <= sampled <= now <= sampled + self.cfg['max_age_s']
            if pose_deadline is not None:
                if self.cancelled.is_set():
                    raise InterruptedError(self.takeover_reason or 'motion cancelled')
                if self.sensors.error or getattr(self.sdk, 'control_fault', None):
                    break
                if not fresh:
                    # Give recovered feedback a full stop confirmation window,
                    # bounded by the enclosing motion deadline.
                    deadline = min(pose_deadline, max(deadline, now + self.cfg['stop_timeout_s']))
            if now >= deadline:
                break
            if fresh and sdk_status_ready(state, self.cfg) and all(math.isfinite(v) for v in (*state['velocity'], state['yaw_speed'])) and max(abs(v) for v in state['velocity']) <= self.cfg['stop_velocity_mps'] and abs(state['yaw_speed']) <= self.cfg['stop_yaw_rps']:
                stable_since = stable_since or now
                if state['received'] != previous_sample:
                    samples += 1
                    previous_sample = state['received']
                if samples >= 2 and now - stable_since >= self.cfg['stop_hold_s']:
                    self.last_stop = dict(stop_confirmed=True, stop_command_sent=True, reason=None)
                    return self.last_stop
            else:
                stable_since = None
                samples = 0
            time.sleep(self.cfg['period_s'])
        self.locked = True
        self.last_stop = dict(stop_confirmed=False, stop_command_sent=True, reason='stop_unconfirmed: feedback timeout')
        return self.last_stop

    def motion_stop(self, deadline=None, *, cancel=False, cancel_reason=None):
        if not self.cfg.get('confirm_motion_stop', True):
            return self.stop(cancel=cancel, confirm=False, cancel_reason=cancel_reason)
        if cancel:
            return self.stop(cancel=True, cancel_reason=cancel_reason)
        if self.wait_for_ssh_pose and deadline is not None:
            return self.stop(pose_deadline=deadline)
        return self.stop()

    def _check_motion(self, deadline, waiting_reason=None):
        if self.superseded.is_set():
            raise InterruptedError("superseded by a newer navigate_relative request")
        if self.cancelled.is_set() or self.ended:
            raise InterruptedError(self.takeover_reason or self.cancel_reason or 'motion cancelled')
        if self.locked:
            raise RuntimeError('motion locked after unconfirmed stop')
        if hasattr(self.sdk, 'control_unavailable_reason'):
            reason = self.sdk.control_unavailable_reason()
            if reason:
                raise RuntimeError(reason)
        elif hasattr(self.sdk, 'control_ready'):
            if not self.sdk.control_ready():
                raise RuntimeError('control unavailable or required wireless feedback stale')
        elif (self.cfg.get('require_remote_feedback', True) and
              hasattr(self.sdk, 'remote_ready') and not self.sdk.remote_ready()):
            raise RuntimeError('wireless controller feedback stale or unavailable')
        now = time.monotonic()
        if now > deadline:
            detail = f' waiting for fresh feedback: {waiting_reason}' if waiting_reason else ''
            raise RuntimeError('action timeout' + detail)
        if now - self.last_heartbeat > self.cfg['heartbeat_timeout_s']:
            self.cancel_reason = self.cancel_reason or 'Planner heartbeat timeout'
            self.cancelled.set()
            raise InterruptedError('Planner heartbeat timeout')

    def check(self, deadline, frame_id=None):
        paused_at = stopped_at = waiting_reason = waiting_error = None
        try:
            while True:
                self._check_motion(deadline, waiting_reason)
                if paused_at is not None and time.monotonic() >= recovery_deadline:
                    raise type(waiting_error)('feedback recovery timeout: ' + waiting_reason)
                try:
                    frame, pose = self._fresh_motion_feedback()
                    if (stopped_at is not None and not self._depth_sampled_after(frame, stopped_at)):
                        raise RGBDNotReady('awaiting depth sampled after feedback pause')
                    break
                except (OdometryNotReady, RGBDNotReady) as exc:
                    if isinstance(exc, OdometryNotReady) and not self.wait_for_ssh_pose:
                        raise
                    waiting_reason = str(exc)
                    waiting_error = exc
                    if stopped_at is None:
                        paused_at = time.monotonic()
                        recovery_deadline = min(deadline, paused_at + self.cfg['feedback_recovery_timeout_s'])
                        stopped = self.motion_stop(recovery_deadline)
                        if stopped['stop_confirmed'] is False:
                            raise RuntimeError(stopped['reason'])
                        stopped_at = time.monotonic()
                    if time.monotonic() >= recovery_deadline:
                        raise type(waiting_error)('feedback recovery timeout: ' + waiting_reason)
                    self.cancelled.wait(min(self.cfg['period_s'], max(0., recovery_deadline-time.monotonic())))
        finally:
            if paused_at is not None:
                self.feedback_pause_s += time.monotonic() - paused_at
        if self.places and self.places.active:
            self.places.append(pose, allow_old=True)
            self.places.require_valid()
        if frame_id is not None and pose.frame_id != frame_id:
            raise RuntimeError('odometry reference changed')
        point = asdict(pose)
        if not self.trace or self.trace[-1]['received'] != point['received']:
            self.trace.append(point)
        return frame, pose

    def _depth_sampled_after(self, frame, stopped_at):
        sampled = frame.depth_sampled_monotonic
        if sampled is None and frame.sampled_monotonic is not None:
            sampled = frame.sampled_monotonic - self.cfg['rgbd_max_skew_s']
        return sampled is not None and sampled > stopped_at

    def forward_clearance(self, frame, distance_m, *, pose=None, heading_error=0.0):
        config = self.cfg.get('forward_clearance')
        if config is None:
            return dict(status='unknown', reason='forward clearance is not configured', distance_m=distance_m)
        dimensions = self.cfg['body_dimensions_m']
        if frame is None or pose is None:
            return forward_clearance(frame, dimensions, config, distance_m)

        # Pair the depth timestamp, which can differ from the RGB timestamp.
        depth_stamp = frame.depth_sampled_monotonic
        if depth_stamp is not None and frame.sampled_monotonic is not None:
            offset = depth_stamp - frame.sampled_monotonic
            frame = replace(frame, sampled_monotonic=depth_stamp,
                            pairing_stamp=None if frame.pairing_stamp is None else frame.pairing_stamp + offset)
        paired = self.sensors.pair(frame)
        if paired is None or paired[0].frame_id != pose.frame_id:
            return dict(status='unknown', reason='depth has no paired motion pose', distance_m=distance_m)
        sampled_pose, _, pair_error = paired
        x, y = body_displacement(pose, sampled_pose)
        yaw = angle(sampled_pose.yaw - pose.yaw)
        cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
        transform = frame.camera_to_body.copy()
        transform[0] = cos_yaw * frame.camera_to_body[0] - sin_yaw * frame.camera_to_body[1]
        transform[1] = sin_yaw * frame.camera_to_body[0] + cos_yaw * frame.camera_to_body[1]
        transform[:2, 3] += (x, y)
        radius = math.hypot(dimensions['length'], dimensions['width']) / 2
        pose_error_s = pair_error + max(0.0, time.monotonic() - pose.received) + pose.clock_error_s
        pose_padding = pose_error_s * (self.cfg['odometry_max_speed_mps']
                                       + radius * self.cfg['odometry_max_yaw_rps'])
        heading_padding = distance_m * abs(math.sin(heading_error)) + radius * abs(heading_error)
        return forward_clearance(frame, dimensions, config, distance_m, camera_to_body=transform,
                                 padding_m=pose_padding + heading_padding)

    def _fresh_motion_feedback(self):
        max_age = self.cfg['max_age_s']
        _, pose = self.sensors.fresh(max_age, require_frame=False)
        state = self.sdk.snapshot()
        if not state or not 0 <= time.monotonic()-state.get('sampled_monotonic', state['received']) <= max_age:
            if self.wait_for_ssh_pose:
                raise OdometryNotReady('SDK pose feedback unavailable or stale')
            raise RuntimeError('SDK state stale, unavailable or error')
        if not sdk_status_ready(state, self.cfg):
            raise RuntimeError('SDK state stale, unavailable or error')
        frame, _ = self.sensors.fresh(max_age, require_pose=False)
        return frame, pose

    def send(self, vx, yaw, control=None, turn_diagnostics=None, *, vy=0., deadline=None):
        with bounded_lock(self.commands, min(move_timeout_s(self.cfg), max(0., deadline-time.monotonic()))
                          if deadline is not None else move_timeout_s(self.cfg)):
            if deadline is not None and time.monotonic() >= deadline:
                raise RuntimeError('action timeout')
            if self.superseded.is_set():
                raise InterruptedError("superseded by a newer navigate_relative request")
            if self.cancelled.is_set() or self.locked or self.ended or (
                    hasattr(self.sdk, 'takeover') and self.sdk.takeover.is_set()):
                raise InterruptedError(self.takeover_reason or self.cancel_reason or 'motion cancelled or locked')
            state = self.sdk.snapshot()
            fields = ('sampled_monotonic', 'received', 'position', 'velocity', 'yaw_speed',
                      'mode', 'gait_type', 'error_code')
            feedback = {key: state.get(key) for key in fields} if state else None
            record = dict(sent_monotonic=time.monotonic(), vx=vx, vyaw=yaw,
                          return_code=None, feedback=feedback)
            if vy:
                record['vy'] = vy
            if control is not None:
                record["control"] = control
            if turn_diagnostics is not None:
                previous = self.moves[-1] if len(self.moves) > turn_diagnostics['first_move_index'] else None
                sent = record['sent_monotonic']
                gap = sent - previous['sent_monotonic'] if previous else None
                sampled = state.get('sampled_monotonic', state['received']) if state else None
                turn_diagnostics.update(
                    command_gap_s=gap,
                    max_command_gap_s=max(gap, previous['turn_diagnostics']['max_command_gap_s']) if previous else 0.0,
                    feedback_age_s=sent - sampled if sampled is not None else None,
                    imu_yaw_rad=state['rpy'][2] if state else None,
                    sdk_source_stamp=state.get('stamp') if state else None,
                )
                record['turn_diagnostics'] = turn_diagnostics
            self.moves.append(record)
            try:
                if hasattr(self.sdk, 'move_until') and deadline is not None:
                    record['return_code'] = self.sdk.move_until(vx, yaw, vy=vy, deadline=deadline)
                else:
                    record['return_code'] = self.sdk.move(vx, yaw, vy=vy) if vy else self.sdk.move(vx, yaw)
            except Exception as error:
                if isinstance(error, MoveError):
                    record['return_code'] = error.code
                record['error'] = str(error)
                raise
            finally:
                record['completed_monotonic'] = time.monotonic()
                record['duration_s'] = record['completed_monotonic'] - record['sent_monotonic']
                if turn_diagnostics is not None:
                    transport = getattr(self.sdk, 'last_move_transport', None)
                    if transport is not None:
                        turn_diagnostics['ssh'] = transport
                    capture = getattr(self.sdk, 'record_capture', None)
                    if capture is not None:
                        capture(dict(record, kind='move'))
            self.motion_count += 1

    def terminate(self):
        with self.takeover_lock:
            completion = self.completed or not self.cancelled.is_set()
            self.cancelled.set()
        stopped = self.stop()
        with self.takeover_lock:
            if stopped["stop_confirmed"] and not self.takeover_reason:
                self.ended = True
                self.completed = completion and not self.locked
            result = dict(ended=self.ended, **stopped)
            result['ready_for_next_instruction'] = self.completed and not self.locked
            if self.takeover_reason:
                result['takeover_reason'] = self.takeover_reason
            return result

    def segment(self, turn_deg, distance_m, deadline=None, path_points=None,
                position_gain=None, min_velocity_mps=None, *, reverse=False, position_tolerance=None):
        if position_gain is None:
            position_gain = self.cfg.get('position_gain', 1.0)
        if min_velocity_mps is None:
            min_velocity_mps = self.cfg.get('min_velocity_mps', 0.0)
        deadline = deadline if deadline is not None else time.monotonic() + self.cfg['action_timeout_s']
        _, start = self.check(deadline)
        target_yaw = angle(start.yaw + math.radians(turn_deg))
        direction = -1. if reverse else 1.
        if position_tolerance is None:
            position_tolerance = self.cfg['position_tolerance_m']
        lateral_tolerance = self.cfg['lateral_tolerance_m']
        heading_limit = self.cfg['heading_limit_rad']
        speed_limit = self.cfg['max_velocity_mps']
        if reverse:
            position_tolerance = min(position_tolerance, .05, distance_m / 5)
            lateral_tolerance = min(lateral_tolerance, .08)
            heading_limit = min(heading_limit, math.radians(15))
            speed_limit = min(speed_limit, MAX_REVERSE_SPEED_MPS)
        rotated, previous_yaw = 0.0, start.yaw
        first_turn_move = len(self.moves)
        for phase in ('turn', 'forward'):
            if phase == 'forward' and distance_m == 0:
                break
            if phase == 'turn':
                progress_timeout = self.cfg['turn_no_progress_timeout_s']
                progress_epsilon = math.radians(self.cfg.get('turn_progress_min_deg', 2.0))
            else:
                progress_timeout = None
            stall_detector = TranslationStallDetector(self.cfg) if phase == 'forward' else None
            feedback_pause = self.feedback_pause_s
            progress_at, progress_remaining = None, None
            while True:
                frame, pose = self.check(deadline, start.frame_id)
                if stall_detector is not None and self.feedback_pause_s != feedback_pause:
                    stall_detector = TranslationStallDetector(self.cfg)
                    feedback_pause = self.feedback_pause_s
                if path_points and len(path_points)>1:
                    from .places import point_distance, xy
                    if min(point_distance(xy(pose),a,b) for a,b in zip(path_points,path_points[1:])) > lateral_tolerance:
                        raise RuntimeError('deviated from recorded path')
                delta_yaw = angle(pose.yaw - previous_yaw)
                rotated += delta_yaw
                self.executed_turn += delta_yaw
                previous_yaw = pose.yaw
                error = angle(target_yaw - pose.yaw)
                if phase == 'turn':
                    error = math.radians(turn_deg) - rotated
                    remaining = abs(error)
                    if remaining <= self.cfg['yaw_tolerance_rad']:
                        break
                    speed = min(self.cfg['max_yaw_rps'],
                                max(self.cfg.get('min_turn_yaw_rps', 0.0),
                                    self.cfg.get('turn_yaw_gain', 1.0) * remaining))
                    vx, yaw = 0, math.copysign(speed, error)
                else:
                    origin = forward_origin
                    travelled = direction * ((pose.x - origin.x) * math.cos(target_yaw)
                                             + (pose.y - origin.y) * math.sin(target_yaw))
                    remaining = distance_m - travelled
                    if remaining <= position_tolerance:
                        break
                    # Only source samples captured after the confirmed turn may authorize forward motion.
                    # sampled_monotonic is the conservative lower bound from ClockMapper.
                    if not self._depth_sampled_after(frame, turned_at):
                        if time.monotonic() > depth_deadline:
                            raise RuntimeError('timeout waiting for depth sampled after turn stop')
                        self.cancelled.wait(self.cfg['period_s'])
                        continue
                    if abs(error) > heading_limit:
                        raise RuntimeError('heading deviated beyond correction limit')
                    lateral = abs(-(pose.x - origin.x) * math.sin(target_yaw) + (pose.y - origin.y) * math.cos(target_yaw))
                    if lateral > lateral_tolerance:
                        raise RuntimeError('lateral deviation exceeded')
                    if not reverse and 'forward_clearance' in self.cfg:
                        clearance = self.forward_clearance(frame, remaining, pose=pose, heading_error=error)
                        if clearance['status'] != 'clear':
                            raise BlockingIOError(f"forward clearance {clearance['status']}: {clearance['reason']}")
                        self._check_motion(deadline)
                    vx = direction * min(speed_limit, max(min_velocity_mps, position_gain * remaining))
                    yaw = 0. if reverse else max(-self.cfg['max_yaw_rps'], min(self.cfg['max_yaw_rps'], error))
                if progress_timeout is not None:
                    now = time.monotonic() - self.feedback_pause_s
                    if progress_at is None or progress_remaining - remaining >= progress_epsilon:
                        progress_at, progress_remaining = now, remaining
                    elif now - progress_at >= progress_timeout:
                        self.no_progress_count += 1
                        raise TurnProgressTimeout(f'no turn progress for {progress_timeout:g}s '
                                                  f'(remaining angle {math.degrees(remaining):.2f}deg)')
                diagnostics = None
                if phase == 'turn' and self.cfg.get('turn_diagnostics', False):
                    diagnostics = dict(
                        first_move_index=first_turn_move, requested_turn_rad=math.radians(turn_deg),
                        target_yaw_rad=target_yaw, rotated_rad=rotated, pose_yaw_rad=pose.yaw,
                        pose_sampled_monotonic=pose.received,
                    )
                self.send(vx, yaw, control=dict(
                    phase=phase, remaining=remaining, heading_error_rad=error),
                    turn_diagnostics=diagnostics, deadline=deadline)
                if stall_detector is not None and stall_detector.observe(self.moves[-1], pose):
                    self.no_progress_count += 1
                    raise TranslationProgressTimeout(
                        f'no forward progress after {stall_detector.count} similar commands with '
                        f'measured {stall_detector.speed_source} speed <= {stall_detector.speed_epsilon:g}m/s '
                        f'(remaining {remaining:.3f}m)')
                self.cancelled.wait(self.cfg['period_s'])
            stopped = self.motion_stop(deadline)
            if stopped['stop_confirmed'] is False:
                raise RuntimeError(stopped['reason'])
            if phase == 'forward':
                _, stopped_pose = self.check(deadline, start.frame_id)
                stopped_distance = ((stopped_pose.x - forward_origin.x) * math.cos(target_yaw)
                                    + (stopped_pose.y - forward_origin.y) * math.sin(target_yaw))
                if abs(distance_m - direction * stopped_distance) > position_tolerance:
                    raise RuntimeError('position outside tolerance after stop')
            turned_at = time.monotonic()
            depth_deadline = min(deadline, turned_at + self.cfg['frame_timeout_s'])
            _, forward_origin = self.check(deadline, start.frame_id)

    def lateral_tolerance(self, lateral_m):
        return min(self.cfg.get('lateral_position_tolerance_m', min(.03, self.cfg['position_tolerance_m'])),
                   abs(lateral_m) / 5)

    def shift_lateral(self, start, lateral_m, deadline):
        tolerance = self.lateral_tolerance(lateral_m)
        heading_limit = min(math.radians(self.cfg.get('lateral_heading_limit_deg', 5)), self.cfg['heading_limit_rad'])
        drift_limit = min(self.cfg.get('lateral_forward_drift_m', .05), self.cfg['lateral_tolerance_m'])
        speed_limit = min(self.cfg.get('max_lateral_velocity_mps', MAX_LATERAL_SPEED_MPS), self.cfg['max_velocity_mps'])
        min_speed = self.cfg.get('min_lateral_velocity_mps', .10)
        direction = math.copysign(1., lateral_m)
        stall_detector = TranslationStallDetector(self.cfg)
        feedback_pause = self.feedback_pause_s

        def remaining_at(pose):
            forward, lateral = body_displacement(start, pose)
            if abs(angle(pose.yaw - start.yaw)) > heading_limit:
                raise RuntimeError('heading drift exceeded during lateral move')
            if abs(forward) > drift_limit:
                raise RuntimeError('forward drift exceeded during lateral move')
            return direction * (lateral_m - lateral)

        while True:
            _, pose = self.check(deadline, start.frame_id)
            if self.feedback_pause_s != feedback_pause:
                stall_detector = TranslationStallDetector(self.cfg)
                feedback_pause = self.feedback_pause_s
            remaining = remaining_at(pose)
            if remaining <= tolerance:
                break
            speed = min(speed_limit, max(min_speed, self.cfg.get('position_gain', 1.) * remaining))
            self.send(0., 0., control=dict(phase='lateral', remaining=remaining), vy=direction * speed, deadline=deadline)
            if stall_detector.observe(self.moves[-1], pose):
                self.no_progress_count += 1
                raise TranslationProgressTimeout(
                    f'no lateral progress after {stall_detector.count} similar commands with '
                    f'measured {stall_detector.speed_source} speed <= {stall_detector.speed_epsilon:g}m/s '
                    f'(remaining {remaining:.3f}m)')
            self.cancelled.wait(self.cfg['period_s'])

        stopped = self.motion_stop(deadline)
        if stopped['stop_confirmed'] is False:
            raise RuntimeError(stopped['reason'])
        _, pose = self.check(deadline, start.frame_id)
        if abs(remaining_at(pose)) > tolerance:
            raise RuntimeError('lateral position outside tolerance after stop')

    def recorded_reverse_path(self, start, distance):
        if not self.places:
            raise BlockingIOError('reverse requires an active recorded path')
        with self.places.lock:
            self.places.require_valid()
            first = self.places.break_indices[-1] if self.places.break_indices else 0
            origin_tolerance = min(.08, self.cfg['lateral_tolerance_m'])
            sector_limit = math.radians(30)
            covered = 0.
            for index in range(len(self.places.path) - 1, first - 1, -1):
                pose = self.places.path[index]
                if pose.received > start.received:
                    continue
                if pose.frame_id != start.frame_id:
                    break
                forward, lateral = body_displacement(start, pose)
                # Stationary heading changes do not erase spatial coverage.
                # Outside the origin's odometry tolerance, require a continuous
                # historical approach in the +/-30 degree rear sector.
                if math.hypot(forward, lateral) <= origin_tolerance:
                    continue
                backward = -forward
                if backward <= 0 or math.atan2(abs(lateral), backward) > sector_limit + 1e-9:
                    break
                if backward > covered:
                    covered = backward
                    if covered >= distance:
                        # Authorization uses the historical sector; execute a
                        # straight reverse at the current heading, without turns.
                        return [(start.x, start.y),
                                (start.x-distance*math.cos(start.yaw), start.y-distance*math.sin(start.yaw))]
        raise BlockingIOError('reverse distance is not covered by a continuous recorded path within the +/-30deg rear sector')

    def follow_path(self, make_plan):
        """Follow recorded geometry using the same lease, controller and stop confirmation."""
        from .places import xy, distance
        if not self.lease.acquire(blocking=False):
            return dict(status='failed',arrived=False,reason='another motion is active')
        result = dict(status='failed',arrived=False,reason=None)
        started = False
        start = None
        returning_to_start = False
        self.moves = []
        self.trace, self.executed_turn = [], 0.
        deadline = time.monotonic()+self.cfg['action_timeout_s']
        try:
            # Validate the target before issuing any motion or stop commands.
            if self.cancelled.is_set() or self.locked or self.ended:
                raise InterruptedError(self.takeover_reason or 'task cancelled, ended or locked')
            if self.wait_for_ssh_pose:
                self.check(deadline)
            plan = make_plan()
            points = plan.pop('points')
            goal = plan.pop('goal')
            from .places import compact_trajectory
            result.update(planned_trajectory=compact_trajectory(points), target_xy=list(goal))
            returning_to_start = plan.get('went_to_place') == 0
            arrival_tolerance = plan.get('arrival_tolerance_m', self.cfg['position_tolerance_m'])
            result.update(plan)
            started = True
            _, start = self.check(deadline)
            if not points or distance(xy(start),points[0])>self.cfg['lateral_tolerance_m']:
                raise RuntimeError('robot moved away from recorded route start')
            # Drop only identical consecutive coordinates, retaining all actual bends.
            points = [p for i,p in enumerate(points) if i==0 or p!=points[i-1]]
            segment_limit = self.cfg['retrace_segment_max_m']
            turn_window = min(.04, segment_limit / 4)
            index = 0
            while index<len(points)-1:
                end = index+1
                covered = distance(points[index], points[end])
                lookahead = end + 1
                # Sample short chords by route length. Keep distinct bends as segment ends.
                while end+1<len(points):
                    candidate = points[end+1]
                    step = distance(points[end], candidate)
                    if covered + step > segment_limit:
                        break
                    lookahead = max(lookahead, end + 1)
                    while lookahead < len(points) - 1 and distance(points[end], points[lookahead]) < turn_window:
                        lookahead += 1
                    x, y = points[end]
                    ahead_x, ahead_y = points[lookahead]
                    if distance(points[index], points[end]) >= turn_window:
                        incoming = math.atan2(y - points[index][1], x - points[index][0])
                        outgoing = math.atan2(ahead_y - y, ahead_x - x)
                        if abs(angle(outgoing - incoming)) >= math.pi / 3:
                            break
                    covered += step
                    end += 1
                target = points[end]
                result['next_waypoint'] = list(target)
                tolerance = arrival_tolerance if end == len(points) - 1 else self.cfg['position_tolerance_m']
                while True:
                    _,pose = self.check(deadline,start.frame_id)
                    remaining=distance(xy(pose),target)
                    if remaining<=tolerance:
                        break
                    turn=angle(math.atan2(target[1]-pose.y,target[0]-pose.x)-pose.yaw)
                    if abs(turn)>self.cfg['yaw_tolerance_rad'] and not self.cfg['rotation_clearance_confirmed']:
                        raise RuntimeError('historical turn requires confirmed rotation clearance')
                    self.segment(math.degrees(turn), remaining, deadline=deadline,
                                 path_points=points[index:end+1], position_tolerance=tolerance)
                index=end
            _,final=self.check(deadline,start.frame_id)
            error=distance(xy(final),goal)
            result['position_error_m']=error
            if error>arrival_tolerance:
                raise RuntimeError('target anchor not reached')
            result.update(status='succeeded',arrived=True)
        except InterruptedError as exc:
            result.update(status='cancelled',reason=str(exc))
        except BlockingIOError as exc:
            result.update(status='blocked',reason=str(exc))
        except TranslationProgressTimeout as exc:
            result.update(status='failed', reason=str(exc), stalled=True)
        except RGBDNotReady as exc:
            result.update(status='failed', reason=str(exc), waiting_for_observation=True)
        except Exception as exc:
            result.update(status='failed',reason=str(exc))
        finally:
            if started:
                confirm_arrival = returning_to_start and result['arrived']
                stopped = self.stop() if confirm_arrival or result.get('stalled') else self.motion_stop()
                result.update(stop_confirmed=stopped['stop_confirmed'], stop_reason=stopped['reason'],
                              stop_command_sent=stopped.get('stop_command_sent', stopped['stop_confirmed']))
                if stopped['stop_confirmed'] is False:
                    result.update(status='failed',arrived=False,reason=stopped['reason'])
                if self.takeover_reason:
                    result['takeover_reason']=self.takeover_reason
                if self.cancelled.is_set():
                    result['arrived']=False
                    if stopped['stop_confirmed'] is not False:
                        result.update(status='cancelled',reason=self.takeover_reason or 'motion cancelled')
                _,final=self.sensors.snapshot()
                fresh_final = (start is not None and final is not None and final.frame_id == start.frame_id
                               and not self.sensors.error
                               and 0 <= time.monotonic() - final.received <= self.cfg['max_age_s'])
                if fresh_final and (returning_to_start or not result['arrived']):
                    result['position_error_m'] = distance(xy(final), goal)
                if confirm_arrival and result['arrived']:
                    if not fresh_final:
                        result.update(status='failed', arrived=False, reason='fresh start arrival pose unavailable')
                    elif result['position_error_m'] > arrival_tolerance:
                        result.update(status='failed', arrived=False, reason='outside start tolerance after stop')
                result.update(final_pose=asdict(final) if final else None,trajectory=self.trace, moves=self.moves,
                              actual_turn_deg=math.degrees(self.executed_turn))
                result['retraced_m']=sum(math.hypot(b['x']-a['x'],b['y']-a['y']) for a,b in zip(self.trace,self.trace[1:]))
                if result['status']=='failed' and stopped['stop_confirmed'] is not False and result['retraced_m']>self.cfg['position_tolerance_m']:
                    result['status']='partial'
            self.lease.release()
        return result

    def _acquire_relative_motion(self):
        """Latest relative request wins; never resume an interrupted action."""
        reason = 'superseded by a newer navigate_relative request'
        with self.relative_requests:
            self.relative_revision += 1
            revision = self.relative_revision
            acquired = self.lease.acquire(blocking=False)
            if acquired:
                interrupted = self.superseded.is_set()
            else:
                self.superseded.set()
                interrupted = True
        deadline = time.monotonic() + stop_budget_s(self.cfg)
        if not acquired:
            while True:
                with self.relative_requests:
                    if revision != self.relative_revision:
                        return dict(status='cancelled', reason=reason)
                    if self.cancelled.is_set() or self.ended:
                        return dict(status='cancelled', reason=self.takeover_reason or self.cancel_reason or 'task cancelled or ended')
                    if self.locked:
                        return dict(status='failed', **self.last_stop)
                    if self.lease.acquire(blocking=False):
                        acquired = True
                        break
                if time.monotonic() >= deadline:
                    return dict(status='failed', reason='timed out waiting for previous action to stop')
                self.cancelled.wait(self.cfg['period_s'])
        if interrupted:
            stopped = self.stop()
            if not stopped['stop_confirmed']:
                self.lease.release()
                return dict(status='failed', stop_reason=stopped['reason'], **stopped)
        with self.relative_requests:
            if revision != self.relative_revision:
                self.lease.release()
                return dict(status='cancelled', reason=reason)
            self.superseded.clear()
        return None

    def execute(self, turn_deg=0, distance_m=0, scan=False, capture=None, *, lateral_m=0.):
        if (any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                for v in (turn_deg, distance_m)) or abs(turn_deg) > 360):
            raise ValueError('finite turn within +/-360 degrees and finite distance required')
        if scan and (not turn_deg or distance_m):
            raise ValueError('scan requires a nonzero turn_deg and zero distance_m')
        if distance_m < 0 and (turn_deg or scan):
            raise ValueError('reverse requires zero turn and a recorded path')
        max_lateral = self.cfg.get('max_lateral_distance_m', MAX_LATERAL_DISTANCE_M)
        if (isinstance(lateral_m, bool) or not isinstance(lateral_m, (int, float))
                or not math.isfinite(lateral_m) or abs(lateral_m) > max_lateral):
            raise ValueError(f'lateral_m must be finite and within ±{max_lateral:g} m')
        if lateral_m and (turn_deg or distance_m or scan):
            raise ValueError('lateral movement requires zero turn and forward distance')
        if scan:
            if not self.lease.acquire(blocking=False):
                return dict(status='failed', reason='another motion is active')
        else:
            rejected = self._acquire_relative_motion()
            if rejected is not None:
                return rejected
        frames, start = [], None
        self.executed_turn = 0.0
        self.moves = []
        self.trace = []
        result = dict(status='failed', reason=None)
        deadline = time.monotonic() + self.cfg["action_timeout_s"]
        try:
            if self.locked or self.ended or self.cancelled.is_set():
                raise RuntimeError('service cancelled, ended or locked; start a new task/service')
            _, start = self.check(deadline)
            if scan:
                if not self.cfg['rotation_clearance_confirmed']:
                    raise RuntimeError('scan requires configured rotation clearance in a controlled area')
                # Planner chooses the signed angular limit. The camera stream
                # supplies intermediate views without 90-degree stop/capture gates.
                if capture is not None:
                    frames.append(capture(after=time.monotonic(), deadline=deadline))
                self.segment(turn_deg, 0, deadline=deadline)
                if capture is not None:
                    frames.append(capture(after=time.monotonic(), deadline=deadline))
            elif lateral_m:
                self.shift_lateral(start, lateral_m, deadline)
            elif distance_m < 0:
                path = self.recorded_reverse_path(start, -distance_m)
                self.segment(0, -distance_m, deadline=deadline, path_points=path, reverse=True)
            else:
                if turn_deg and not self.cfg['rotation_clearance_confirmed']:
                    raise RuntimeError('turn requires confirmed rotation clearance')
                min_turn_deg = self.cfg.get('relative_min_turn_deg', 0.0)
                if turn_deg and min_turn_deg:
                    # Allow the closed loop to stop within tolerance after reaching the minimum.
                    min_target_deg = min_turn_deg + math.degrees(self.cfg['yaw_tolerance_rad'])
                    turn_deg = math.copysign(max(abs(turn_deg), min_target_deg), turn_deg)
                self.segment(turn_deg, distance_m, deadline=deadline)
            if self.superseded.is_set():
                raise InterruptedError('superseded by a newer navigate_relative request')
            if self.cancelled.is_set():
                raise InterruptedError('motion cancelled')
            result['status'] = 'succeeded'
        except InterruptedError as exc:
            result.update(status='cancelled', reason=str(exc))
        except BlockingIOError as exc:
            result.update(status='blocked', reason=str(exc))
        except TranslationProgressTimeout as exc:
            result.update(status='failed', reason=str(exc), stalled=True)
        except RGBDNotReady as exc:
            result.update(status='failed', reason=str(exc), waiting_for_observation=True)
        except Exception as exc:
            result.update(status='failed', reason=str(exc))
        finally:
            stopped = self.stop() if result.get('stalled') else self.motion_stop()
            result['stop_confirmed'] = stopped['stop_confirmed']
            result['stop_command_sent'] = stopped.get('stop_command_sent', stopped['stop_confirmed'])
            result['stop_reason'] = stopped['reason']
            if result['stop_confirmed'] is False:
                result['status'] = 'failed'
                result['reason'] = stopped['reason']
            _, end = self.sensors.snapshot()
            result['final_pose'] = asdict(end) if end else None
            result['moves'] = self.moves
            result['trajectory'] = self.trace
            if self.takeover_reason:
                result['takeover_reason'] = self.takeover_reason
                if result['stop_confirmed'] is not False:
                    result.update(status='cancelled', reason=self.takeover_reason)
            if start and end and start.frame_id == end.frame_id:
                result['actual_distance_m'] = math.hypot(end.x - start.x, end.y - start.y)
                result['actual_turn_deg'] = math.degrees(self.executed_turn)
                distance_tolerance = self.cfg['position_tolerance_m']
                if lateral_m:
                    _, result['actual_lateral_m'] = body_displacement(start, end)
                    result['actual_turn_deg'] = math.degrees(angle(end.yaw - start.yaw))
                    distance_tolerance = self.lateral_tolerance(lateral_m)
                if distance_m < 0:
                    result['actual_forward_m'], _ = body_displacement(start, end)
                if result['status'] == 'failed' and result['stop_confirmed'] is not False and (
                        result['actual_distance_m'] > distance_tolerance or
                        abs(result['actual_turn_deg']) > math.degrees(self.cfg['yaw_tolerance_rad'])):
                    result['status'] = 'partial'
            if frames:
                result['frames'] = frames
            self.lease.release()
        return result
