"""Single-forward VLA -> bounded odometry targets -> the shared Go2 controller."""
from dataclasses import asdict
import json
import math
import queue
import threading
import time
import uuid
from urllib.request import Request, build_opener, ProxyHandler

from .go2 import TranslationProgressTimeout, TurnProgressTimeout, angle


class VLABridge:
    def __init__(self, controller, options):
        if options.get('view_num', 4) != 1:
            raise ValueError('Go2 VLA bridge requires vla.view_num=1')
        self.options = options
        self.c = controller
        self.url = options.get('url', 'http://127.0.0.1:8000').rstrip('/')
        self.session = None
        self.opener = build_opener(ProxyHandler({}))

    def request(self, endpoint, data=None):
        body = json.dumps(data, allow_nan=False).encode() if data is not None else None
        request = Request(self.url+endpoint, data=body, headers={'Content-Type': 'application/json'})
        timeout = 1. if endpoint == '/cancel' else self.c.cfg['vla_request_timeout_s']
        with self.opener.open(request, timeout=timeout) as response:
            return json.load(response)

    def _rpc(self, endpoint, data, deadline, frame_id, reference=None):
        if endpoint in ('/predict', '/reset'):
            data = dict(data, request_id=data.get('request_id', uuid.uuid4().hex),
                        request_budget_s=max(.001, min(self.c.cfg['vla_request_timeout_s'], deadline-time.monotonic())))
        # Daemon request can finish after cancellation; only this owning loop may consume it.
        result = queue.Queue(maxsize=1)
        def predict():
            try:
                result.put((True, self.request(endpoint, data)))
            except Exception as exc:
                result.put((False, exc))
        threading.Thread(target=predict, daemon=True).start()
        try:
            return self._wait_rpc(result, deadline, frame_id, reference)
        finally:
            # A normal reply has been consumed only if the waiter returned.
            # Exceptions revoke queued/late requests independently of GPU execution.
            if endpoint in ('/predict', '/reset') and not getattr(result, 'consumed', False):
                self.session = None
                try:
                    self.request('/cancel', dict(task_id=data['task_id'], request_ids=[data['request_id']]))
                except Exception:
                    pass  # Server admission also enforces request_budget_s.

    def _wait_rpc(self, result, deadline, frame_id, reference):
        while True:
            _, current = self.c.check(deadline, frame_id)
            state = self.c.sdk.snapshot()
            if (not state or max(abs(v) for v in state['velocity']) > self.c.cfg['stop_velocity_mps'] or
                    abs(state['yaw_speed']) > self.c.cfg['stop_yaw_rps']):
                raise RuntimeError('robot is not stationary during VLA inference')
            if reference:
                self._validate_reference(reference, current)
            try:
                ok, value = result.get(timeout=self.c.cfg['period_s'])
                if not ok:
                    raise RuntimeError('VLA request failed: '+str(value))
                # Cancellation or invalid inputs arriving with the reply win over the prediction.
                _, current = self.c.check(deadline, frame_id)
                if reference:
                    self._validate_reference(reference, current)
                result.consumed = True
                return value
            except queue.Empty:
                continue

    def _validate_reference(self, reference, pose):
        cfg = self.c.cfg
        expected = reference['pose']
        if (time.monotonic()-reference['sampled_monotonic'] > cfg['vla_prediction_max_age_s'] or
                pose.frame_id != expected['frame_id']):
            raise RuntimeError('VLA prediction reference expired or changed')
        if (math.hypot(pose.x-expected['x'], pose.y-expected['y']) > cfg['vla_pose_drift_m'] or
                abs(angle(pose.yaw-expected['yaw'])) > cfg['vla_pose_drift_rad']):
            raise RuntimeError('robot moved during VLA inference; discard prediction')

    def _target(self, navigation, frame, reference):
        cfg = self.c.cfg
        if (not isinstance(navigation, list) or len(navigation) < 2 or
                any(not isinstance(w, (list, tuple)) or len(w) != 3 or
                    any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in w)
                    for w in navigation)):
            raise ValueError('invalid VLA waypoints')
        # Waypoints are cumulative relative to the reference image pose.
        index = cfg.get('vla_waypoint_index', 1)
        if index >= len(navigation):
            raise ValueError('VLA waypoint index exceeds returned prediction length')
        x, y, theta = [float(v)*gain for v, gain in zip(navigation[index], cfg['vla_waypoint_scale'])]
        last = [float(v)*gain for v, gain in zip(navigation[-1], cfg['vla_waypoint_scale'])]
        if not all(math.isfinite(v) for v in (x, y, theta, *last)):
            raise ValueError('VLA waypoint calibration overflow')
        stop_suggested = math.hypot(last[0], last[1]) < .25 and abs(last[2]) < math.pi/6
        if stop_suggested:
            return None, True
        if x < -cfg['position_tolerance_m']:
            raise BlockingIOError('VLA predicted a backward prefix; no reverse movement allowed')
        matrix = frame.camera_to_body
        axis = matrix[:2, 2]
        if math.hypot(*axis) < 1e-6:
            raise ValueError('front camera axis cannot be projected onto the body plane')
        mount_yaw = math.atan2(axis[1], axis[0])
        tx, ty = float(matrix[0, 3]), float(matrix[1, 3])
        # Convert optical-forward/left translation to the body, including camera lever arm.
        bx = tx + math.cos(mount_yaw)*x-math.sin(mount_yaw)*y - (math.cos(theta)*tx-math.sin(theta)*ty)
        by = ty + math.sin(mount_yaw)*x+math.cos(mount_yaw)*y - (math.sin(theta)*tx+math.cos(theta)*ty)
        pose = reference['pose']
        return dict(x=pose['x']+math.cos(pose['yaw'])*bx-math.sin(pose['yaw'])*by,
                    y=pose['y']+math.sin(pose['yaw'])*bx+math.cos(pose['yaw'])*by,
                    yaw=angle(pose['yaw']+theta), frame_id=pose['frame_id']), False

    def run(self, instruction, task_id, capture):
        c, cfg = self.c, self.c.cfg
        min_turn = math.radians(cfg.get('vla_min_turn_deg', 0.0))
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError('instruction must be nonempty')
        if not c.lease.acquire(blocking=False):
            return dict(status='failed', reason='another motion is active')
        c.moves = []
        c.trace, c.executed_turn = [], 0.
        motion_count=c.motion_count
        places=c.places if c.places and c.places.active else None
        start_index=max(0,len(places.snapshot()[0])-1) if places else None
        if places:
            with places.lock:
                places.waypoints=[]
        deadline = time.monotonic()+cfg['vla_call_timeout_s']
        result = dict(status='failed', reason=None, cycles=0, vla_stop_suggested=False,
                      continuation_required=True, predictions=[], vla_request_count=0,
                      vla_inference_times_s=[], vla_model_times_s=[])
        start = None
        replanned_after_turn_stall = False
        try:
            if c.cancelled.is_set() or c.ended or c.locked:
                raise InterruptedError(c.takeover_reason or 'task cancelled, ended or locked')
            _, start = c.check(deadline)
            stopped = c.stop(pose_deadline=min(deadline, time.monotonic()+cfg['feedback_recovery_timeout_s']))
            if stopped['stop_confirmed'] is False:
                raise RuntimeError(stopped['reason'])
            c.check(deadline, start.frame_id)
            info = self._rpc('/info', None, deadline, start.frame_id)
            from navgpt.vla.acceptance import check_info
            check_info(info, self.options, cfg['vla_waypoint_scale'])
            if self.session != task_id:
                self._rpc('/reset', dict(task_id=task_id), deadline, start.frame_id)
                self.session = task_id
            while result['cycles'] < cfg['vla_max_cycles']:
                c.check(deadline, start.frame_id)
                stopped = c.stop(pose_deadline=min(deadline, time.monotonic()+cfg['feedback_recovery_timeout_s']))
                if not stopped['stop_confirmed']:
                    raise RuntimeError(stopped['reason'])
                observation = capture(after=time.monotonic(), require_pose=True, deadline=deadline)
                frame, _ = c.check(deadline, start.frame_id)
                # Installation calibration is immutable during this service task.
                reference = dict(node_id=observation['observation_id'],
                                 sampled_monotonic=observation['sampled_monotonic'],
                                 pose=observation['paired_pose'])
                request_id = uuid.uuid4().hex
                result['vla_request_count'] += 1
                reply = self._rpc('/predict', dict(rgb_front=observation['rgb'], view_num=1,
                                   text=instruction, task_id=task_id, request_id=request_id,
                                   reference=reference), deadline, start.frame_id, reference)
                for field, samples in (('inference_duration_s', 'vla_inference_times_s'),
                                       ('model_duration_s', 'vla_model_times_s')):
                    value = reply.get(field)
                    if type(value) in (int, float) and math.isfinite(value) and value >= 0:
                        result[samples].append(value)
                if (reply.get('request_id') != request_id or reply.get('task_id') != task_id or
                        reply.get('reference') != reference or reply.get('waypoint_units') != 'metres_radians' or
                        reply.get('waypoint_frame') != 'camera_forward_left'):
                    raise RuntimeError('VLA reply reference or coordinate convention mismatch')
                target, suggested = self._target(reply.get('navigation'), frame, reference)
                result['predictions'].append(dict(
                    request_id=request_id, reference=reference, target=target,
                    waypoint_index=cfg.get('vla_waypoint_index', 1),
                    navigation=reply['navigation']))
                if suggested:
                    result.update(vla_stop_suggested=True, continuation_required=False)
                    break  # Planner retains endpoint authority; do not end the task here.
                _, pose = c.check(deadline, start.frame_id)
                self._validate_reference(reference, pose)
                dx, dy = target['x']-pose.x, target['y']-pose.y
                distance = math.hypot(dx, dy)
                turn = angle(math.atan2(dy, dx)-pose.yaw) if distance > cfg['position_tolerance_m'] else angle(target['yaw']-pose.yaw)
                limit = cfg.get('vla_max_turn_rad')
                bounded_turn = turn if limit is None else max(-limit, min(limit, turn))
                forward = distance if limit is None or abs(turn) <= limit else 0.
                if abs(bounded_turn) > cfg['yaw_tolerance_rad']:
                    if not cfg['rotation_clearance_confirmed']:
                        raise RuntimeError('VLA turn requires confirmed rotation clearance')
                    # The shared controller can stop one yaw tolerance short of its target.
                    bounded_turn = math.copysign(max(abs(bounded_turn), min_turn + cfg['yaw_tolerance_rad']),
                                                 bounded_turn)
                try:
                    c.segment(math.degrees(bounded_turn), forward,
                              deadline=min(deadline, time.monotonic()+cfg['action_timeout_s']),
                              position_gain=cfg.get('vla_position_gain', cfg.get('position_gain', 1.0)),
                              min_velocity_mps=cfg.get('vla_min_velocity_mps', cfg.get('min_velocity_mps', 0.0)))
                except TurnProgressTimeout as exc:
                    result['predictions'][-1]['motion_reason'] = str(exc)
                    if replanned_after_turn_stall:
                        raise
                    stopped = c.motion_stop(deadline)
                    if stopped['stop_confirmed'] is False:
                        raise RuntimeError(stopped['reason']) from exc
                    # Discard the stalled prefix. The next iteration captures a new
                    # frame and its paired pose after confirming the robot has stopped.
                    replanned_after_turn_stall = True
                    continue
                result['cycles'] += 1
            c.check(deadline, start.frame_id)
            result['status'] = 'succeeded'
        except InterruptedError as exc:
            result.update(status='cancelled', reason=str(exc))
        except BlockingIOError as exc:
            result.update(status='blocked', reason=str(exc))
        except TurnProgressTimeout as exc:
            result.update(status='partial', reason=str(exc))
        except TranslationProgressTimeout as exc:
            result.update(status='partial' if result['cycles'] else 'failed', reason=str(exc), stalled=True)
        except Exception as exc:
            result.update(status='partial' if result['cycles'] else 'failed', reason=str(exc))
        finally:
            stopped = c.stop() if result.get('stalled') else c.motion_stop()
            result.update(stop_confirmed=stopped['stop_confirmed'], stop_reason=stopped['reason'],
                          stop_command_sent=stopped.get('stop_command_sent', stopped['stop_confirmed']))
            if stopped['stop_confirmed'] is False:
                result.update(status='failed', reason=stopped['reason'])
            if c.takeover_reason:
                result['takeover_reason'] = c.takeover_reason
                if result['stop_confirmed'] is not False:
                    result.update(status='cancelled', reason=c.takeover_reason)
            _, final = c.sensors.snapshot()
            result.update(final_pose=asdict(final) if final else None, trajectory=c.trace, moves=c.moves,
                          actual_turn_deg=math.degrees(c.executed_turn))
            if start and final and start.frame_id == final.frame_id:
                result['actual_distance_m'] = math.hypot(final.x-start.x, final.y-start.y)
            if places:
                result['waypoints']=places.finish_vla(start_index) if c.motion_count>motion_count else []
            c.lease.release()
        return result
