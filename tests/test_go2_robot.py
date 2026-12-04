"""Offline physical-controller checks. Run in an environment with requirements-go2.txt."""
import base64
import json
from dataclasses import replace
from io import BytesIO
import math
from pathlib import Path
import threading
import time
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest('Go2 hardware tests need numpy in the robot environment')
import yaml
from PIL import Image

from navgpt.robot.api import Robot
from navgpt.robot.clearance import forward_clearance
from navgpt.robot.config import validate_config
from navgpt.robot.go2 import Controller, MoveError, angle
from navgpt.robot.sensors import Sensors, Pose, RGBD

ROOT = Path(__file__).resolve().parents[1]


def config():
    return yaml.safe_load((ROOT / 'configs/experiments/go2.example.yaml').read_text())['robot']


def motion_record(robot):
    path = robot.diagnostics_dir / f'motion_{robot.task_id}.jsonl'
    return json.loads(path.read_text().splitlines()[-1])


def frame(depth=3.):
    return RGBD(np.zeros((12, 16, 3), dtype=np.uint8), np.full((12, 16), depth),
                dict(fx=16., fy=16., cx=8., cy=6.),
                np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, .45], [0, 0, 0, 1.]]),
                100., 'hardware_clock', time.monotonic())


class FakeSDK:
    def __init__(self, sensors):
        self.sensors = sensors
        self.moves, self.stops = [], 0
        self.stop_code = 0
        self.stale = False
        self.no_progress = False
        self.moving = False
        self.quit = threading.Event()
        self.thread = threading.Thread(target=self.publish, daemon=True)
        self.thread.start()

    def publish(self):
        while not self.quit.wait(.001):
            with self.sensors.lock:
                if self.sensors.frame is not None:
                    f = self.sensors.frame
                    p=self.sensors.pose
                    if p is not None:
                        updated=Pose(p.x,p.y,p.yaw,time.monotonic()-.0001,p.frame_id)
                        self.sensors.pose=updated
                        self.sensors.history.append(updated)
                        if self.sensors.odometry_listener:
                            self.sensors.odometry_listener(updated)
                    self.sensors.frame = RGBD(f.rgb, f.depth, f.intrinsics, f.camera_to_body,
                                              f.sampled_ms + 1, f.time_domain, time.monotonic(), time.monotonic() - .0001)

    def snapshot(self):
        return dict(received=time.monotonic() - (100 if self.stale else 0),
                    velocity=[.2 if self.moving else 0, 0, 0], yaw_speed=0,
                    error_code=0, rpy=[0, 0, self.sensors.pose.yaw if self.sensors.pose else 0])

    def move(self, vx, yaw, *, vy=0.):
        self.moves.append((vx, yaw))
        if not self.no_progress:
            p = self.sensors.pose
            dt = .1
            y = angle(p.yaw + yaw * dt)
            with self.sensors.lock:
                self.sensors.pose = Pose(p.x + (vx * math.cos(y) - vy * math.sin(y)) * dt,
                                         p.y + (vx * math.sin(y) + vy * math.cos(y)) * dt, y,
                                         time.monotonic(), p.frame_id)

        return 0

    def stop(self):
        self.stops += 1
        return self.stop_code

    def close(self):
        self.quit.set()
        self.thread.join()


class RobotTests(unittest.TestCase):
    def setUp(self):
        self.cfg = config()
        self.cfg.update(period_s=.001, stop_hold_s=.003, stop_timeout_s=.03,
                        max_age_s=10., max_velocity_mps=1., max_yaw_rps=4.,
                        action_timeout_s=2.,
                        rotation_clearance_confirmed=True,odometry_max_speed_mps=1000.,odometry_max_yaw_rps=1000.,
                        odometry_jump_margin_m=1.,odometry_jump_margin_rad=1.)
        self.sensors = Sensors()
        self.sensors.frame = frame()
        self.sensors.pose = Pose(0, 0, 0, time.monotonic(), 'odom')
        self.sensors.reference = 'odom'
        self.sdk = FakeSDK(self.sensors)
        self.addCleanup(self.sdk.close)
        self.c = Controller(self.sdk, self.sensors, self.cfg)

    def test_lateral_relative_uses_body_heading_and_confirms_stop(self):
        with self.sensors.lock:
            self.sensors.pose = Pose(0, 0, math.pi / 2, time.monotonic(), 'odom')
        robot = Robot(self.c, self.sensors)
        self.addCleanup(robot.close)
        robot.call('go2__begin_task', {'task_id': 'task'})
        for direction in (1, -1):
            before = self.sensors.pose
            out = robot.call('go2__navigate_relative', dict(task_id='task', turn_deg=0,
                                                           distance_m=0, lateral_m=direction * .2))
            self.assertEqual(out['status'], 'succeeded', out)
            self.assertTrue(out['stop_confirmed'])
            self.assertAlmostEqual(out['actual_lateral_m'], direction * .2, delta=.03)
            self.assertAlmostEqual(out['final_pose']['x'] - before.x, -out['actual_lateral_m'])
            self.assertAlmostEqual(out['final_pose']['yaw'], before.yaw)
            self.assertTrue(out['move_count'])
            self.assertTrue(all(m['vx'] == m['vyaw'] == 0 and 0 < direction * m['vy'] <= .15 for m in motion_record(robot)['moves']))

    def test_lateral_rejects_mixed_requests_and_fails_on_no_progress(self):
        for turn, forward, lateral in ((5, 0, .2), (0, .1, .2), (0, 0, .31), (0, 0, float('nan'))):
            with self.assertRaises(ValueError):
                self.c.execute(turn, forward, lateral_m=lateral)
        self.assertEqual(self.sdk.moves, [])
        self.sdk.no_progress = True
        self.cfg['no_progress_command_count'] = 10
        out = self.c.execute(lateral_m=.2)
        self.assertEqual(out['status'], 'failed', out)
        self.assertIn('no lateral progress', out['reason'])
        self.assertTrue(out['stop_confirmed'])

    def test_cancel_stops_lateral_commands(self):
        self.sdk.no_progress = True
        started = threading.Event()
        outcomes = []
        def move(*args, **kwargs):
            started.set()
            return original_move(*args, **kwargs)

        original_move = self.sdk.move
        with patch.object(self.sdk, 'move', side_effect=move) as commands:
            worker = threading.Thread(target=lambda: outcomes.append(self.c.execute(lateral_m=-.2)))
            worker.start()
            try:
                self.assertTrue(started.wait(1))
                self.assertTrue(self.c.stop(cancel=True)['stop_confirmed'])
            finally:
                worker.join(2)
            count = commands.call_count
            self.assertEqual(outcomes[0]['status'], 'cancelled')
            self.assertTrue(outcomes[0]['stop_confirmed'])
            self.assertNotEqual(self.c.execute(lateral_m=-.2)['status'], 'succeeded')
            self.assertEqual(commands.call_count, count)

    def test_motion_always_requires_rgbd(self):
        self.sensors.frame = None
        self.cfg['feedback_recovery_timeout_s'] = .03
        result = self.c.execute(0, .3)
        self.assertIn('feedback recovery timeout', result['reason'])
        self.assertFalse(self.sdk.moves)

    def test_forward_motion_uses_pose_and_stops(self):
        out = self.c.execute(0, .3)
        self.assertEqual(out['status'], 'succeeded', out)
        self.assertTrue(out['stop_confirmed'])
        self.assertAlmostEqual(out['actual_distance_m'], .3, delta=.035)
        self.assertEqual([(row["vx"], row["vyaw"]) for row in out["moves"]], self.sdk.moves)
        self.assertTrue(all(row["feedback"]["error_code"] == 0 for row in out["moves"]))
        self.assertTrue(all(row["return_code"] == 0 for row in out["moves"]))
        self.assertTrue(self.sdk.moves)
        self.assertGreater(self.sdk.stops, 0)

    def test_failed_move_retains_feedback_and_return_code(self):
        for error, code in ((MoveError(7, 'send failed'), 7), (TimeoutError('timeout'), None)):
            with self.subTest(code=code), patch.object(self.sdk, 'move', side_effect=error):
                result = self.c.execute(0, .3)
                self.assertEqual(result['status'], 'failed')
                self.assertTrue(result['stop_confirmed'])
                self.assertEqual(len(result['moves']), 1)
                row = result['moves'][0]
                self.assertEqual(row['return_code'], code)
                self.assertEqual(row['error'], str(error))
                self.assertLessEqual(row['sent_monotonic'], time.monotonic())
                self.assertEqual(row['feedback']['velocity'], [0, 0, 0])

    def test_configured_standby_status_allows_motion_and_stop_confirmation(self):
        self.cfg['sdk_ready_status_codes'] = [0, 100]
        original = self.sdk.snapshot
        with patch.object(self.sdk, 'snapshot', side_effect=lambda: dict(original(), error_code=100)):
            out = self.c.execute(0, .1)
        self.assertEqual(out['status'], 'succeeded', out)
        self.assertTrue(out['stop_confirmed'])
        self.assertTrue(self.sdk.moves)

    def test_unconfigured_firmware_status_blocks_motion(self):
        self.cfg['sdk_ready_status_codes'] = [0, 100]
        original = self.sdk.snapshot
        with patch.object(self.sdk, 'snapshot', side_effect=lambda: dict(original(), error_code=999)):
            out = self.c.execute(0, .1)
        self.assertFalse(out['stop_confirmed'])
        self.assertEqual(self.sdk.moves, [])

    def test_idle_pose_change_is_recorded_without_revoking_task(self):
        self.sdk.close()
        robot = Robot(self.c, self.sensors)
        self.addCleanup(robot.close)
        robot.call('go2__begin_task', {'task_id': 'idle-change'})
        initial = self.sensors.pose
        changed = Pose(initial.x + .25, initial.y, initial.yaw + .1,
                       initial.received + .1, initial.frame_id)
        robot._record_pose(changed)
        time.sleep(self.cfg['period_s'] * 3)
        self.assertIsNone(robot.places.error)
        self.assertFalse(self.c.cancelled.is_set())
        self.assertEqual(robot.places.snapshot()[0][-1], changed)

    def test_forward_rechecks_distance_after_stop(self):
        original = self.sdk.stop
        def stop():
            code = original()
            if self.sdk.stops == 2:
                with self.sensors.lock:
                    p = self.sensors.pose
                    self.sensors.pose = Pose(p.x-.06, p.y, p.yaw, time.monotonic(), p.frame_id)
            return code
        with patch.object(self.sdk, 'stop', side_effect=stop):
            result = self.c.execute(0, .3)
        self.assertEqual(result['status'], 'partial', result)
        self.assertEqual(result['reason'], 'position outside tolerance after stop')
        self.assertTrue(result['stop_confirmed'])

    def test_relative_short_motion_uses_configured_velocity_floor(self):
        self.cfg.update(position_gain=2., min_velocity_mps=.2, max_velocity_mps=.3)
        result = self.c.execute(0, .08)
        self.assertEqual(result['status'], 'succeeded', result)
        self.assertTrue(result['stop_confirmed'])
        self.assertTrue(result['moves'])
        for row in result['moves']:
            self.assertGreaterEqual(row['vx'], .2)
            self.assertLessEqual(row['vx'], .3)
            self.assertEqual(row['control']['phase'], 'forward')
            self.assertGreater(row['control']['remaining'], self.cfg['position_tolerance_m'])

    def test_turn_diagnostics_are_opt_in_and_record_command_timing(self):
        normal = self.c.execute(20, 0)
        self.assertTrue(normal['moves'])
        self.assertNotIn('turn_diagnostics', normal['moves'][0])
        self.cfg['turn_diagnostics'] = True
        result = self.c.execute(-20, 0)
        self.assertTrue(result['stop_confirmed'])
        first, second = result['moves'][:2]
        self.assertIsNone(first['turn_diagnostics']['command_gap_s'])
        self.assertAlmostEqual(second['turn_diagnostics']['command_gap_s'],
                               second['sent_monotonic'] - first['sent_monotonic'])
        self.assertAlmostEqual(second['turn_diagnostics']['requested_turn_rad'], math.radians(-20))
        self.assertLess(second['turn_diagnostics']['rotated_rad'], 0)

    def test_small_turns_use_minimum_rate_and_stop_within_tolerance(self):
        self.cfg.update(relative_min_turn_deg=0.0, turn_yaw_gain=2.0, min_turn_yaw_rps=.2, max_yaw_rps=.6)
        for degrees in (-4., 4.):
            with self.subTest(degrees=degrees):
                result = self.c.execute(degrees, 0)
                self.assertEqual(result['status'], 'succeeded', result)
                self.assertTrue(result['stop_confirmed'])
                rates = [row['vyaw'] for row in result['moves']]
                self.assertTrue(rates)
                self.assertTrue(all(.2 <= abs(rate) <= .6 for rate in rates))
                self.assertTrue(all(rate * degrees > 0 for rate in rates))
                self.assertAlmostEqual(result['actual_turn_deg'], degrees,
                                       delta=math.degrees(self.cfg['yaw_tolerance_rad']))

    def test_turn_rate_reverses_after_overshoot(self):
        self.cfg.update(relative_min_turn_deg=0.0, turn_yaw_gain=2., min_turn_yaw_rps=.2, max_yaw_rps=.6)
        original = self.sdk.move
        initial = self.sensors.pose.yaw
        overshot = False
        def move(vx, yaw):
            nonlocal overshot
            original(vx, yaw)
            if not overshot:
                with self.sensors.lock:
                    p = self.sensors.pose
                    self.sensors.pose = Pose(p.x, p.y, initial + math.radians(4) + .04,
                                             time.monotonic(), p.frame_id)
                overshot = True
        with patch.object(self.sdk, 'move', side_effect=move):
            result = self.c.execute(4., 0)
        self.assertEqual(result['status'], 'succeeded', result)
        self.assertTrue(result['stop_confirmed'])
        self.assertTrue(any(row['vyaw'] < 0 for row in result['moves']))

    def test_signed_large_turn_is_not_shortest_direction(self):
        out = self.c.execute(270, 0)
        self.assertEqual(out['status'], 'succeeded', out)
        self.assertAlmostEqual(out['actual_turn_deg'], 270, delta=3)
        self.assertTrue(all(yaw > 0 for _, yaw in self.sdk.moves))

    def test_forward_ignores_geometric_obstacle_depth(self):
        self.sensors.frame = frame(.4)
        out = self.c.execute(0, .1)
        self.assertEqual(out['status'], 'succeeded', out)
        self.assertTrue(self.sdk.moves)
        self.assertTrue(out['stop_confirmed'])

    def test_missing_odometry_never_moves(self):
        self.sensors.pose = None
        out = self.c.execute(0, .3)
        self.assertEqual(out['status'], 'failed')
        self.assertIn('odometry', out['reason'])
        self.assertFalse(self.sdk.moves)

    def test_stale_rgbd_never_moves(self):
        self.sdk.close()
        self.cfg['max_age_s'] = .01
        self.cfg['action_timeout_s'] = .06
        self.sensors.frame = frame()
        time.sleep(.02)
        out = self.c.execute(0, .3)
        self.assertIn('stale', out['reason'])
        self.assertTrue(out['stop_confirmed'])
        self.assertFalse(self.c.cancelled.is_set())
        self.assertFalse(self.c.locked)
        self.assertFalse(self.sdk.moves)

    def test_motion_stops_during_camera_dropout_and_resumes_after_a_new_frame(self):
        self.cfg.update(action_timeout_s=1., no_progress_command_count=10)
        robot = Robot(self.c, self.sensors)
        self.addCleanup(robot.close)
        robot.call('go2__begin_task', {'task_id': 'task'})
        stop_requested = threading.Event()
        move, stop = self.sdk.move, self.sdk.stop

        def lose_camera(vx, yaw):
            code = move(vx, yaw)
            if len(self.sdk.moves) == 1:
                with self.sensors.lock:
                    self.sensors.frame = None
            return code

        def stop_without_camera():
            if self.sensors.frame is None:
                stop_requested.set()
            return stop()

        output = []
        with patch.object(self.sdk, 'move', side_effect=lose_camera), patch.object(self.sdk, 'stop', side_effect=stop_without_camera):
            worker = threading.Thread(target=lambda: output.append(self.c.execute(0, .3)))
            worker.start()
            try:
                self.assertTrue(stop_requested.wait(.5))
                worker.join(.08)
                self.assertTrue(worker.is_alive())
                self.assertEqual(len(self.sdk.moves), 1)
                self.assertFalse(robot.call('go2__heartbeat', {'task_id': 'task'})['cancelled'])
                self.assertFalse(robot.health()['rgbd_ready'])
            finally:
                with self.sensors.lock:
                    self.sensors.frame = frame()
                worker.join(2)
        self.assertEqual(output[0]['status'], 'succeeded', output[0])
        self.assertTrue(output[0]['stop_confirmed'])
        self.assertGreater(len(self.sdk.moves), 1)

    def test_observe_forward_waits_for_first_frame(self):
        robot = Robot(self.c, self.sensors)
        self.addCleanup(robot.close)
        with self.sensors.lock:
            self.sensors.frame = None
        output = []
        worker = threading.Thread(target=lambda: output.append(robot.observe_forward(after=time.monotonic())))
        worker.start()
        try:
            worker.join(.03)
            self.assertTrue(worker.is_alive())
        finally:
            with self.sensors.lock:
                self.sensors.frame = frame()
            worker.join(1)
        self.assertIn('rgb', output[0])
        self.assertFalse(self.sdk.moves)

    def test_stationary_feedback_stops_before_action_deadline(self):
        self.sdk.no_progress = True
        self.cfg.update(action_timeout_s=1., no_progress_command_count=10, confirm_motion_stop=False)
        out = self.c.execute(0, .3)
        self.assertEqual(out['status'], 'failed')
        self.assertIn('no forward progress', out['reason'])
        self.assertTrue(out['stalled'])
        self.assertEqual(self.c.no_progress_count, 1)
        self.assertTrue(self.sdk.moves)
        self.assertTrue(out['stop_confirmed'])
        self.assertFalse(self.c.cancelled.is_set())

    def test_stalled_turn_stops_and_does_not_advance_to_forward_phase(self):
        self.sdk.no_progress = True
        self.cfg.update(turn_no_progress_timeout_s=.04, turn_progress_min_deg=2., action_timeout_s=1.)
        out = self.c.execute(20, .7)
        self.assertEqual(out['status'], 'failed')
        self.assertIn('no turn progress', out['reason'])
        self.assertEqual(self.c.no_progress_count, 1)
        self.assertTrue(out['moves'])
        self.assertTrue(all(move['vx'] == 0 for move in out['moves']))
        self.assertTrue(out['stop_confirmed'])

    def test_forward_progress_does_not_reset_when_pose_rocks_back_and_forth(self):
        self.cfg.update(action_timeout_s=1., no_progress_command_count=10, progress_epsilon=.04)
        self.sdk.no_progress = True
        move = self.sdk.move

        def rock(vx, yaw):
            code = move(vx, yaw)
            x = .32 if len(self.sdk.moves) % 2 else .34
            with self.sensors.lock:
                self.sensors.pose = Pose(x, 0., 0., time.monotonic(), 'odom')
            return code

        with patch.object(self.sdk, 'move', side_effect=rock):
            out = self.c.execute(0, .70)
        self.assertEqual(out['status'], 'partial')
        self.assertIn('no forward progress', out['reason'])
        self.assertAlmostEqual(out['actual_distance_m'], .33, delta=.02)
        self.assertTrue(out['stop_confirmed'])

    def test_stopping_rpc_error_locks_later_motion(self):
        self.sdk.stop_code = 1
        out = self.c.execute(0, 0)
        self.assertEqual(out['status'], 'failed')
        self.assertFalse(out['stop_confirmed'])
        self.assertTrue(self.c.locked)
        self.sdk.stop_code = 0
        before = len(self.sdk.moves)
        self.c.execute(0, 1)
        self.assertEqual(before, len(self.sdk.moves))

    def test_stale_or_moving_stop_feedback_is_unconfirmed(self):
        for attr in ('stale', 'moving'):
            with self.subTest(attr=attr):
                setattr(self.sdk, attr, True)
                self.assertFalse(self.c.stop()['stop_confirmed'])
                setattr(self.sdk, attr, False)

    def test_ssh_motion_waits_at_stop_until_fresh_pose_and_keeps_task(self):
        self.cfg.update(transport='ssh', odometry_source='sdk',
                        action_timeout_s=1., no_progress_command_count=10)
        self.c = Controller(self.sdk, self.sensors, self.cfg)
        robot = Robot(self.c, self.sensors)
        self.addCleanup(robot.close)
        robot.call('go2__begin_task', {'task_id': 'task'})
        stop_requested = threading.Event()
        move, stop = self.sdk.move, self.sdk.stop

        def lose_feedback(vx, yaw):
            code = move(vx, yaw)
            if len(self.sdk.moves) == 1:
                self.sdk.stale = True
            return code

        def stop_while_stale():
            if self.sdk.stale:
                stop_requested.set()
            return stop()

        output = []
        with patch.object(self.sdk, 'move', side_effect=lose_feedback), patch.object(self.sdk, 'stop', side_effect=stop_while_stale):
            worker = threading.Thread(target=lambda: output.append(self.c.execute(0, .3)))
            worker.start()
            try:
                self.assertTrue(stop_requested.wait(.5))
                worker.join(.08)  # Exceeds both stop confirmation and no-progress windows.
                self.assertTrue(worker.is_alive())
                self.assertEqual(len(self.sdk.moves), 1)
                self.assertFalse(robot.call('go2__heartbeat', {'task_id': 'task'})['cancelled'])
                self.assertFalse(self.c.locked)
            finally:
                self.sdk.stale = False
                worker.join(2)
        self.assertEqual(output[0]['status'], 'succeeded', output[0])
        self.assertTrue(output[0]['stop_confirmed'])
        self.assertGreater(len(self.sdk.moves), 1)
        self.assertIsNone(robot.places.error)

    def test_cancel_interrupts_active_motion_and_cannot_resume(self):
        self.sdk.no_progress = True
        robot = Robot(self.c, self.sensors)
        self.addCleanup(robot.close)
        task_inputs = {'task_id': 'task'}
        robot.call('go2__begin_task', task_inputs)
        output = []
        worker = threading.Thread(target=lambda: output.append(self.c.execute(0, 100)))
        worker.start()
        deadline = time.monotonic()+1
        while not self.sdk.moves and worker.is_alive() and time.monotonic() < deadline:
            time.sleep(.001)
        self.assertTrue(self.sdk.moves)
        robot.call('go2__cancel_motion', task_inputs)
        self.assertEqual(robot.call('go2__heartbeat', task_inputs)['cancel_reason'], 'cancel_motion requested')
        sends_after_stop = len(self.sdk.moves)
        worker.join(timeout=1)
        self.assertFalse(worker.is_alive())
        self.assertEqual(output[0]['status'], 'cancelled')
        self.c.execute(0, 1)
        self.assertEqual(sends_after_stop, len(self.sdk.moves))

    def test_relative_request_preempts_and_confirms_stop_before_replacement(self):
        self.cfg['confirm_motion_stop'] = False
        started = threading.Event()
        outcomes = []
        events = []
        original_move, original_stop = self.sdk.move, self.sdk.stop
        def move(vx, yaw, **kw):
            events.append(('move', threading.current_thread().name))
            started.set()
            return original_move(vx, yaw, **kw)
        def stop():
            events.append(('stop', threading.current_thread().name))
            return original_stop()
        with patch.object(self.sdk, 'move', side_effect=move), patch.object(self.sdk, 'stop', side_effect=stop):
            worker = threading.Thread(name='old-motion', target=lambda: outcomes.append(self.c.execute(0, 100)))
            worker.start()
            try:
                self.assertTrue(started.wait(1))
                replacement = self.c.execute(0, .3)
            finally:
                worker.join(1)
        self.assertFalse(worker.is_alive())
        self.assertEqual(outcomes[0]['status'], 'cancelled', outcomes)
        self.assertIn('superseded', outcomes[0]['reason'])
        self.assertEqual(replacement['status'], 'succeeded', replacement)
        first_new = next(i for i, e in enumerate(events) if e == ('move', threading.current_thread().name))
        self.assertIn(('stop', 'old-motion'), events[:first_new])
        self.assertIn(('stop', threading.current_thread().name), events[:first_new])
        self.assertNotIn(('move', 'old-motion'), events[first_new:])
        self.assertFalse(self.c.cancelled.is_set())
        self.assertFalse(self.c.locked)

    def test_replacement_never_moves_after_unconfirmed_stop(self):
        started = threading.Event()
        outcomes = []
        original = self.sdk.move
        callers = []
        def move(*args, **kwargs):
            callers.append(threading.current_thread().name)
            started.set()
            return original(*args, **kwargs)
        with patch.object(self.sdk, 'move', side_effect=move):
            worker = threading.Thread(target=lambda: outcomes.append(self.c.execute(0, 100)))
            worker.start()
            try:
                self.assertTrue(started.wait(1))
                self.sdk.stop_code = 2
                replacement = self.c.execute(0, .3)
            finally:
                worker.join(1)
        self.assertFalse(worker.is_alive())
        self.assertEqual(replacement['status'], 'failed', replacement)
        self.assertFalse(replacement['stop_confirmed'])
        self.assertTrue(self.c.locked)
        self.assertNotIn(threading.current_thread().name, callers)

    def test_latest_relative_request_supersedes_pending_replacement(self):
        started, stopping, release = threading.Event(), threading.Event(), threading.Event()
        outcomes, callers = {}, []
        original_move, original_stop = self.sdk.move, self.sdk.stop
        def move(*args, **kwargs):
            callers.append(threading.current_thread().name)
            started.set()
            return original_move(*args, **kwargs)
        def stop():
            if threading.current_thread().name == 'old' and started.is_set():
                stopping.set()
                release.wait(1)
            return original_stop()
        def run(name, distance):
            outcomes[name] = self.c.execute(0, distance)
        old = threading.Thread(name='old', target=run, args=('old', 100))
        pending = threading.Thread(name='pending', target=run, args=('pending', .3))
        latest = threading.Thread(name='latest', target=run, args=('latest', .4))
        with patch.object(self.sdk, 'move', side_effect=move), patch.object(self.sdk, 'stop', side_effect=stop):
            old.start()
            try:
                self.assertTrue(started.wait(1))
                pending.start()
                self.assertTrue(stopping.wait(1))
                latest.start()
                deadline = time.monotonic() + 1
                while self.c.relative_revision < 3 and time.monotonic() < deadline:
                    time.sleep(.001)
                self.assertEqual(self.c.relative_revision, 3)
            finally:
                release.set()
                for worker in (old, pending, latest):
                    if worker.ident is not None:
                        worker.join(1)
        self.assertTrue(all(not worker.is_alive() for worker in (old, pending, latest)))
        self.assertEqual(outcomes['old']['status'], 'cancelled', outcomes)
        self.assertEqual(outcomes['pending']['status'], 'cancelled', outcomes)
        self.assertEqual(outcomes['latest']['status'], 'succeeded', outcomes)
        self.assertNotIn('pending', callers)
        self.assertIn('latest', callers)

    def test_action_deadline_is_distinct_from_no_progress(self):
        self.cfg.update(action_timeout_s=.1, no_progress_command_count=10000)
        self.sdk.no_progress = True
        out = self.c.execute(0, 1)
        self.assertEqual(out['reason'], 'action timeout')
        self.assertTrue(self.sdk.moves)
        self.assertTrue(out['stop_confirmed'])

    def test_http_protocol_exercises_forward_motion_and_termination(self):
        from navgpt.robot import api
        import json
        from urllib.request import Request, build_opener, ProxyHandler
        urlopen = build_opener(ProxyHandler({})).open
        servers = []
        actual_server = api.ThreadingHTTPServer
        def factory(address, handler):
            server = actual_server(address, handler)
            servers.append(server)
            return server
        robot = Robot(self.c, self.sensors)
        self.addCleanup(robot.close)
        with patch.object(api, 'ThreadingHTTPServer', side_effect=factory):
            worker = threading.Thread(target=api.serve, args=(robot, '127.0.0.1', 0), daemon=True)
            worker.start()
            deadline = time.monotonic() + 1
            while not servers and time.monotonic() < deadline:
                time.sleep(.001)
            self.assertTrue(servers)
            server = servers[0]
            url = 'http://127.0.0.1:' + str(server.server_port)
            try:
                with urlopen(url + '/health', timeout=2) as response:
                    self.assertEqual(json.load(response)['platform'], 'go2')
                def call(name, **inputs):
                    body = json.dumps({'inputs': dict(inputs, task_id='task')}).encode()
                    request = Request(url + '/call/go2__' + name, data=body,
                                      headers={'Content-Type': 'application/json'})
                    with urlopen(request, timeout=2) as response:
                        return json.load(response)['outputs']
                self.assertTrue(call('begin_task')['accepted'])
                initial = call('planner_observation')
                self.assertIn('rgb', initial)
                self.assertEqual(call('observe_node', place=initial['node_id'])['rgb'], initial['rgb'])
                self.assertEqual(len(call('observe_node')['places']), 1)
                out = call('navigate_relative', turn_deg=0, distance_m=.2)
                self.assertEqual(out['status'], 'succeeded', out)
                self.assertIn('rgb', out['observation'])
                self.assertTrue(out['trajectory'])
                self.assertEqual(len(call('scan_surroundings', turn_deg=60)['frames']), 2)
                self.assertTrue(call('terminate_episode')['ended'])
            finally:
                server.shutdown()
                worker.join(timeout=2)

    def test_observe_node_preserves_evidence_and_never_reads_live_sensors(self):
        with self.sensors.lock:
            self.sensors.history.append(self.sensors.pose)
            self.sensors.frame = replace(self.sensors.frame, sampled_monotonic=self.sensors.pose.received)
        robot = Robot(self.c, self.sensors)
        self.addCleanup(robot.close)
        robot.call('go2__begin_task', {'task_id': 'task'})
        first = robot.call('go2__planner_observation', {'task_id': 'task'})
        second = robot.call('go2__planner_observation', {'task_id': 'task'})
        self.assertEqual((first['node_id'], second['node_id']), (0, 0))
        before = (len(self.sdk.moves), self.sdk.stops)
        self.sensors.frame = self.sensors.pose = None
        with patch.object(self.sensors, 'fresh', side_effect=AssertionError('no live capture')):
            listing = robot.call('go2__observe_node', {'task_id': 'task'})
            out = robot.call('go2__observe_node', {'task_id': 'task', 'place': 0})
        self.assertEqual([n['id'] for n in listing['places']], [0])
        self.assertNotIn('rgb', listing)
        self.assertTrue(out['historical'])
        for key in ('rgb', 'sampled_ms', 'time_domain', 'received_monotonic', 'pose_context'):
            self.assertEqual(out[key], first[key])
        self.assertEqual(before, (len(self.sdk.moves), self.sdk.stops))
        self.assertEqual(len(robot.evidence), len({first['observation_id'], second['observation_id']}))
        with self.assertRaises(ValueError):
            robot.observe_node(99)
        with self.assertRaises(ValueError):
            robot.observe_node(True)

    def test_heartbeat_expiry_prevents_motion(self):
        self.c.last_heartbeat -= 100
        out = self.c.execute(0, 1)
        self.assertEqual(out['status'], 'cancelled')
        self.assertIn('heartbeat', out['reason'])
        self.assertFalse(self.sdk.moves)

    def test_scan_stops_at_planner_selected_heading_without_return(self):
        for turn in (60, -90, 270):
            start = self.sensors.pose.yaw
            with self.subTest(turn=turn), patch.object(self.c, 'segment', wraps=self.c.segment) as segment:
                out = self.c.execute(turn_deg=turn, scan=True, capture=lambda **_: {'yaw': self.sensors.pose.yaw})
                self.assertEqual(out['status'], 'succeeded', out)
                self.assertEqual(len(out['frames']), 2)
                self.assertAlmostEqual(angle(out['frames'][0]['yaw'] - start), 0, delta=.04)
                self.assertAlmostEqual(angle(self.sensors.pose.yaw - start - math.radians(turn)), 0, delta=.04)
                self.assertAlmostEqual(out['actual_turn_deg'], turn, delta=3)
                self.assertEqual(segment.call_count, 1)

    def test_scan_rejects_missing_zero_or_invalid_angular_limits(self):
        for turn in (0, 361, float('nan'), True):
            with self.subTest(turn=turn), self.assertRaises(ValueError):
                self.c.execute(turn_deg=turn, scan=True, capture=lambda **_: {})
        self.assertFalse(self.sdk.moves)

    def test_cancelled_scan_keeps_frames_without_restoring_heading(self):
        captures = []
        def capture(**_):
            captures.append({'yaw': self.sensors.pose.yaw})
            if len(captures) == 2:
                self.c.cancelled.set()
            return captures[-1]
        out = self.c.execute(turn_deg=90, scan=True, capture=capture)
        self.assertEqual(out['status'], 'cancelled')
        self.assertEqual(len(out['frames']), 2)
        self.assertAlmostEqual(self.sensors.pose.yaw, math.pi/2, delta=.04)

    def test_scan_requires_rotation_clearance(self):
        self.cfg['rotation_clearance_confirmed'] = False
        out = self.c.execute(turn_deg=90, scan=True, capture=lambda **_: {})
        self.assertIn('clearance', out['reason'])
        self.assertFalse(self.sdk.moves)

    def test_startup_can_claim_takeover_but_requires_safe_handback(self):
        robot = Robot(self.c, self.sensors)
        self.addCleanup(robot.close)
        reason = 'manual takeover: wireless controller input'
        self.c.manual_takeover(reason)
        self.c.takeover_stop.join(timeout=1)
        self.sdk.takeover = threading.Event()
        self.sdk.takeover.set()
        with self.assertRaises(ValueError):
            robot.call('go2__begin_task', {'task_id': 'startup'})
        claimed = robot.call('go2__begin_task', {'task_id': 'startup', 'accept_takeover': True})
        self.assertEqual(claimed['takeover_reason'], reason)
        self.assertTrue(self.c.locked)
        self.assertTrue(self.c.cancelled.is_set())
        self.assertEqual(robot.call('go2__navigate_relative', {
            'task_id': 'startup', 'turn_deg': 0, 'distance_m': .1})['status'], 'cancelled')
        with self.assertRaises(ValueError):
            robot.call('go2__begin_task', {'task_id': 'other', 'accept_takeover': True})
        inputs = {'task_id': 'startup', 'new_task_id': 'resumed'}
        with patch.object(self.sdk, 'rearm', create=True) as rearm:
            with patch.object(self.c, 'stop', return_value={'stop_confirmed': False}):
                with self.assertRaises(RuntimeError):
                    robot.call('go2__resume_task', inputs)
                rearm.assert_not_called()
            rearm.side_effect = RuntimeError('remote is active')
            with self.assertRaisesRegex(RuntimeError, 'remote is active'):
                robot.call('go2__resume_task', inputs)
            self.assertEqual(robot.task_id, 'startup')
            self.assertTrue(self.c.locked)
            rearm.side_effect = self.sdk.takeover.clear
            robot.call('go2__resume_task', inputs)
        self.assertEqual(robot.task_id, 'resumed')
        self.assertIsNone(self.c.takeover_reason)
        self.assertFalse(self.c.locked)
        self.assertFalse(self.c.cancelled.is_set())
        self.assertFalse(self.sdk.moves)

    def test_observation_and_health_do_not_move(self):
        robot = Robot(self.c, self.sensors)
        self.addCleanup(robot.close)
        robot.call('go2__begin_task', {'task_id': 'task'})
        out = robot.call('go2__planner_observation', {'task_id': 'task'})
        self.assertIn('rgb', out)
        with Image.open(BytesIO(base64.b64decode(out['rgb']))) as rgb:
            self.assertEqual(rgb.size, (16, 12))
        self.assertNotIn('depth_png', out)
        self.assertNotIn('depth_legend', out)
        self.assertTrue(out['pose_context_fresh'])
        self.assertIsNotNone(out['pose'])
        self.assertFalse(robot.health()['slam'])
        self.assertEqual(self.sdk.stops, 0)
        self.assertFalse(self.sdk.moves)
        with self.assertRaises(ValueError):
            robot.call('go2__begin_task', {'task_id': 'second'})
        with self.assertRaises(ValueError):
            robot.call('go2__navigate_relative', {'task_id': 'second', 'turn_deg': 0, 'distance_m': .1})

    def test_removed_reference_tool_is_not_supported(self):
        robot = Robot(self.c, self.sensors)
        self.addCleanup(robot.close)
        robot.call('go2__begin_task', {'task_id': 'task'})
        with self.assertRaisesRegex(ValueError, 'unsupported Go2 function'):
            robot.call('go2__describe_tool', {'task_id': 'task', 'name': 'navigate_relative'})
        self.assertFalse(self.sdk.moves)
        self.assertEqual(self.sdk.stops, 0)

    def test_health_exposes_control_error_independently_of_sensor_error(self):
        robot = Robot(self.c, self.sensors)
        self.addCleanup(robot.close)
        reason = 'SSH onboard control status stale or invalid'
        with patch.object(self.sdk, 'control_unavailable_reason', return_value=reason, create=True):
            health = robot.health()
        self.assertTrue(health['rgbd_ready'])
        self.assertTrue(health['sdk_ready'])
        self.assertFalse(health['control_ready'])
        self.assertFalse(health['motion_ready'])
        self.assertEqual(health['control_error'], reason)
        self.assertIsNone(health['sensor_error'])

    def test_control_watchdog_cancels_route_and_confirms_stop_from_live_feedback(self):
        robot = Robot(self.c, self.sensors)
        self.addCleanup(robot.close)
        robot.call('go2__begin_task', {'task_id': 'task'})
        self.sdk.control_fault = 'command timeout=True'
        deadline = time.monotonic() + .5
        while not self.c.last_stop['stop_confirmed'] and time.monotonic() < deadline:
            time.sleep(.001)
        heartbeat = robot.call('go2__heartbeat', {'task_id': 'task'})
        self.assertTrue(heartbeat['cancelled'])
        self.assertEqual(heartbeat['control_fault'], self.sdk.control_fault)
        self.assertEqual(robot.places.error, self.sdk.control_fault)
        self.assertTrue(self.c.last_stop['stop_confirmed'])
        self.assertIsNone(self.sensors.error)

    def test_termination_requires_stop_confirmation_and_here(self):
        robot = Robot(self.c, self.sensors)
        self.addCleanup(robot.close)
        robot.call('go2__begin_task', {'task_id': 'task'})
        with self.assertRaises(ValueError):
            robot.call('go2__terminate_episode', {'where': 'start', 'task_id': 'task'})
        self.sdk.stop_code = 1
        self.assertFalse(robot.call('go2__terminate_episode', {'task_id': 'task'})['ended'])
        self.sdk.stop_code = 0
        self.assertTrue(robot.call('go2__terminate_episode', {'task_id': 'task'})['ended'])
        self.assertTrue(robot.call('go2__terminate_episode', {'task_id': 'task'})['stop_confirmed'])

    def test_automatic_image_reuses_fresh_cache_without_motion_or_next_frame_wait(self):
        robot = Robot(self.c, self.sensors)
        self.addCleanup(robot.close)
        robot.call('go2__begin_task', {'task_id': 'task'})
        self.sdk.close()  # No future frames: a cached fresh frame must suffice.
        with self.c.lease, patch.object(self.c, 'stop', side_effect=AssertionError('camera must not stop')):
            first = robot.call('go2__planner_observation', {'task_id': 'task'})
            second = robot.call('go2__planner_observation', {'task_id': 'task'})
        self.assertEqual(first['sampled_ms'], second['sampled_ms'])
        self.assertTrue(first['motion_active'])
        self.assertTrue(first['at_start'])
        self.assertNotIn('places', first)
        self.assertEqual(self.sdk.moves, [])
        self.assertEqual(self.sdk.stops, 0)
        with self.sensors.lock:
            stale = time.monotonic() - 100
            self.sensors.frame = replace(self.sensors.frame, received=stale, sampled_monotonic=stale)
        with patch.object(self.c.cancelled, 'wait', side_effect=AssertionError('do not wait for a new frame')):
            feedback = robot.call('go2__planner_observation', {'task_id': 'task'})
            self.assertFalse(feedback['observation_available'])
            self.assertIn('stale', feedback['observation_error'])
            self.assertNotIn('rgb', feedback)
        with self.assertRaisesRegex(ValueError, 'unsupported'):
            robot.call('go2__observe_forward', {'task_id': 'task'})

    def test_driver_stop_is_separate_from_camera_and_preserves_the_task(self):
        robot = Robot(self.c, self.sensors)
        self.addCleanup(robot.close)
        task_inputs = dict(task_id='task')
        robot.call('go2__begin_task', task_inputs)
        self.assertTrue(robot.call('go2__confirm_stop', task_inputs)['stop_confirmed'])
        stops = self.sdk.stops
        evidence = robot.call('go2__planner_observation', task_inputs)
        self.assertEqual(self.sdk.stops, stops)
        self.assertTrue(self.c.last_stop['stop_confirmed'])
        self.assertTrue(evidence['rgb'])
        self.assertEqual(evidence['pose']['frame_id'], 'odom')
        self.assertTrue(evidence['at_start'])
        self.assertFalse(self.c.ended)
        self.assertFalse(self.c.cancelled.is_set())
        move = robot.call('go2__navigate_relative', dict(task_inputs, turn_deg=0, distance_m=.2))
        self.assertEqual(move['status'], 'succeeded')
        result = robot.call('go2__terminate_episode', dict(task_inputs, success=False))
        self.assertTrue(result['stop_confirmed'])
        self.assertFalse(result['success'])
        self.assertFalse(robot.call('go2__terminate_episode', task_inputs)['success'])

    def test_heartbeat_observes_completed_termination(self):
        from concurrent.futures import ThreadPoolExecutor
        robot = Robot(self.c, self.sensors)
        self.addCleanup(robot.close)
        robot.call('go2__begin_task', {'task_id': 'task'})
        self.cfg['stop_timeout_s'] = .2
        stopping, release = threading.Event(), threading.Event()
        original = self.sdk.stop

        def stop():
            stopping.set()
            release.wait(1)
            return original()

        with patch.object(self.sdk, 'stop', side_effect=stop), ThreadPoolExecutor(2) as pool:
            ending = pool.submit(robot.call, 'go2__terminate_episode', {'task_id': 'task'})
            self.assertTrue(stopping.wait(1))
            heartbeat = pool.submit(robot.call, 'go2__heartbeat', {'task_id': 'task'})
            try:
                time.sleep(.01)
                self.assertFalse(heartbeat.done())
            finally:
                release.set()
            self.assertTrue(ending.result(timeout=1)['ended'])
            self.assertTrue(heartbeat.result(timeout=1)['ended'])

    def test_reference_change_invalidates_motion(self):
        self.sensors.update_odometry(0, 0, 0, 'another', time.monotonic())
        out = self.c.execute(0, .1)
        self.assertIn('frame changed', out['reason'])
        self.assertFalse(self.sdk.moves)

    def test_odometry_validity_staleness_and_order(self):
        self.sensors.update_odometry(0, 0, 0, 'odom', time.monotonic(), valid=False)
        with self.assertRaises(RuntimeError):
            self.sensors.fresh(1)
        self.sensors.update_odometry(0, 0, 0, 'odom', time.monotonic() - 100)
        with self.assertRaises(RuntimeError):
            self.sensors.fresh(1)
        with self.assertRaises(ValueError):
            self.sensors.update_odometry(0, 0, 0, 'odom', time.monotonic() - 200)

    def test_unknown_depth_pixels_do_not_gate_forward_motion(self):
        for depth in (0., float('nan'), .1):
            with self.subTest(depth=depth):
                self.sensors.frame = frame(depth)
                out = self.c.execute(0, .1)
                self.assertEqual(out['status'], 'succeeded', out)
                self.assertTrue(out['stop_confirmed'])
        self.assertTrue(self.sdk.moves)

    def test_forward_clearance_distinguishes_hits_missing_depth_and_blind_space(self):
        dimensions = self.cfg['body_dimensions_m']
        clearance = dict(floor_z_m=0., margin_m=.03, min_depth_m=.2)
        sample = frame()
        transform = sample.camera_to_body.copy()
        transform[2, 3] = .2
        sample = replace(sample, camera_to_body=transform,
                         intrinsics=dict(fx=25., fy=25., cx=32., cy=24.),
                         depth=np.full((48, 64), 3.))
        for point, depth, status in (
                ((24, 32), 3., 'clear'), ((24, 32), .5, 'blocked'),
                ((24, 32), .25, 'unknown'), ((24, 32), 0., 'unknown'),
                ((24, 44), .5, 'clear'), ((15, 32), .5, 'blocked'),
                ((9, 32), .5, 'clear'), ((34, 32), .5, 'clear')):
            with self.subTest(point=point, depth=depth):
                image = sample.depth.copy()
                image[point] = depth
                check = forward_clearance(replace(sample, depth=image), dimensions, clearance, .4)
                self.assertEqual(check['status'], status, check)
        blind = dict(clearance, min_depth_m=.4)
        self.assertEqual(forward_clearance(sample, dimensions, blind, .4)['status'], 'unknown')
        narrow = replace(sample, intrinsics=dict(sample.intrinsics, fy=60.))
        self.assertEqual(forward_clearance(narrow, dimensions, clearance, .4)['status'], 'unknown')

    def test_configured_forward_clearance_gates_execution_without_planner_query(self):
        self.cfg.update(forward_clearance=dict(floor_z_m=0., margin_m=.03, min_depth_m=.2),
                        odometry_max_speed_mps=2., odometry_max_yaw_rps=4.)
        validate_config(self.cfg)
        robot = Robot(self.c, self.sensors)
        self.addCleanup(robot.close)
        robot.call('go2__begin_task', {'task_id': 'task'})
        for depth, expected in ((.42, 'blocked'), (0., 'unknown'), (3., 'clear')):
            with self.subTest(depth=depth):
                sample = frame()
                transform = sample.camera_to_body.copy()
                transform[2, 3] = .2
                with self.sensors.lock:
                    self.sensors.frame = replace(sample, camera_to_body=transform,
                        intrinsics=dict(fx=25., fy=25., cx=32., cy=24.),
                        depth=np.full((48, 64), depth))
                outcome = self.c.execute(0, .2)
                self.assertTrue(outcome['stop_confirmed'], outcome)
                if expected == 'clear':
                    self.assertEqual(outcome['status'], 'succeeded', outcome)
                    self.assertGreater(len(self.sdk.moves), 0)
                else:
                    self.assertEqual(outcome['status'], 'blocked', outcome)
                    self.assertIn('forward clearance ' + expected, outcome['reason'])
                    self.assertEqual(self.sdk.moves, [])

    def test_front_mounted_camera_counts_hits_and_preserves_near_blind_space(self):
        dimensions = self.cfg['body_dimensions_m']
        clearance = dict(floor_z_m=0., margin_m=.03, min_depth_m=.2)
        sample = frame()
        transform = sample.camera_to_body.copy()
        transform[:3, 3] = (dimensions['length'] / 2, 0., .20)
        for depth, expected in ((.30, 'blocked'), (3., 'unknown')):
            with self.subTest(depth=depth):
                front = replace(sample, camera_to_body=transform, depth=np.full((12, 16), depth))
                result = forward_clearance(front, dimensions, clearance, .4)
                self.assertEqual(result['status'], expected, result)

    def test_config_requires_measured_fields(self):
        validate_config(config())
        for cap in (0, 64):
            cfg = dict(config(), place_max_nodes=cap)
            validate_config(cfg)
        for cap in (-1, True, 1.5):
            with self.assertRaises(ValueError):
                validate_config(dict(config(), place_max_nodes=cap))
        cfg = config()
        cfg['max_velocity_mps'] = float('nan')
        with self.assertRaises(ValueError):
            validate_config(cfg)
        for values in ((90, -1), (float('nan'), 0), (True, 0), (0, float('inf'))):
            with self.assertRaises(ValueError):
                self.c.execute(*values)

    def test_defers_speed_confirmation_to_episode_termination(self):
        self.cfg['confirm_motion_stop'] = False
        self.sdk.moving = True
        move = self.c.execute(0, .12)
        self.assertEqual(move['status'], 'succeeded', move['reason'])
        self.assertTrue(move['stop_command_sent'])
        self.assertIsNone(move['stop_confirmed'])
        self.sdk.moving = False
        self.assertTrue(self.c.terminate()['stop_confirmed'])


class SDKAdapterTests(unittest.TestCase):
    def test_sdk_wiring_and_no_implicit_movement(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import MagicMock, call
        from navgpt.robot.go2 import SDK
        factory, avoidance, subscriber = MagicMock(), MagicMock(), MagicMock()
        client = avoidance.return_value
        client.SwitchGet.return_value = (0, True)
        client.SwitchSet.return_value = 0
        client.Move.return_value = client.UseRemoteCommandFromApi.return_value = 0
        modules = {
            'unitree_sdk2py.core.channel': SimpleNamespace(ChannelFactoryInitialize=factory, ChannelSubscriber=subscriber),
            'unitree_sdk2py.go2.obstacles_avoid.obstacles_avoid_client': SimpleNamespace(ObstaclesAvoidClient=avoidance),
            'unitree_sdk2py.idl.unitree_go.msg.dds_': SimpleNamespace(SportModeState_=object, WirelessController_=object, LowState_=object),
        }
        with patch.dict(sys.modules, modules):
            sdk = SDK(dict(config(), require_remote_feedback=False))
        factory.assert_called_once_with(0, config()['network_interface'])
        client.Init.assert_called_once()
        client.Move.assert_not_called()
        client.SwitchSet.assert_called_once_with(True)
        client.UseRemoteCommandFromApi.assert_not_called()
        self.assertEqual(subscriber.call_count, 3)
        subscriber.assert_any_call(config()['state_topic'], object)
        subscriber.assert_any_call(config()['remote_topic'], object)
        subscriber.return_value.Init.assert_any_call(sdk._state, 10)
        subscriber.return_value.Init.assert_any_call(sdk._remote, 10)
        sdk._state(SimpleNamespace(position=[0., 0., 0.], velocity=[0, 0, 0], yaw_speed=0,
                                  imu_state=SimpleNamespace(rpy=[0, 0, 1]), error_code=0,
                                  stamp=SimpleNamespace(sec=1, nanosec=2)))
        self.assertEqual(sdk.snapshot()['position'], [0., 0., 0.])
        sdk._battery(SimpleNamespace(bms_state=SimpleNamespace(soc=73)))
        self.assertEqual(sdk.battery_snapshot()['battery_percent'], 73)
        self.assertLess(sdk.battery_snapshot()['battery_age_s'], 1)
        sdk.move(.1, .2)
        sdk.move(.2, .0)
        sdk.move(0., 0., vy=-.12)
        sdk.close()
        self.assertEqual(client.Move.call_args_list,
                         [call(.1, 0., .2), call(.2, 0., .0), call(0., -.12, 0.), call(0., 0., 0.)])
        self.assertEqual(client.UseRemoteCommandFromApi.call_args_list, [call(True), call(False)])
        self.assertEqual(subscriber.return_value.Close.call_count, 3)

    def test_d455_alignment_units_intrinsics_and_shared_cache(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import MagicMock
        from navgpt.robot.sensors import D455
        sensors = Sensors()
        rs = MagicMock()
        rs.stream.color, rs.stream.depth = 'color', 'depth'
        rs.format.rgb8, rs.format.z16 = 'rgb8', 'z16'
        rs.pipeline.return_value.start.return_value.get_device.return_value.first_depth_sensor.return_value.get_depth_scale.return_value = .001
        color, depth = MagicMock(), MagicMock()
        color.get_data.return_value = np.zeros((2, 2, 3), dtype=np.uint8)
        color.get_timestamp.return_value = 1234
        color.get_frame_timestamp_domain.return_value = 'hardware_clock'
        depth.get_timestamp.return_value = 1224
        depth.get_frame_timestamp_domain.return_value = 'hardware_clock'
        depth.get_data.return_value = np.full((2, 2), 1200, dtype=np.uint16)
        depth.profile.as_video_stream_profile.return_value.intrinsics = SimpleNamespace(
            fx=2, fy=2, ppx=1, ppy=1, model='none', coeffs=[0] * 5)
        aligned = rs.align.return_value.process.return_value
        aligned.get_color_frame.return_value, aligned.get_depth_frame.return_value = color, depth

        def next_frame(timeout_ms):
            if rs.pipeline.return_value.try_wait_for_frames.call_count < 2:
                return False, None
            return True, rs.frameset.return_value

        rs.pipeline.return_value.try_wait_for_frames.side_effect = next_frame
        camera = D455(sensors, config()['camera'])
        with patch.dict(sys.modules, {'pyrealsense2': rs}):
            camera.start()
            deadline = time.monotonic() + 1
            while sensors.frame is None and time.monotonic() < deadline:
                time.sleep(.001)
            camera.close()
        self.assertIsNotNone(sensors.frame)
        self.assertIsNone(sensors.error)
        np.testing.assert_allclose(sensors.frame.depth, 1.2)
        self.assertEqual(sensors.frame.intrinsics['fx'], 2)
        self.assertEqual(sensors.frame.time_domain, 'hardware_clock')
        self.assertAlmostEqual(sensors.frame.sampled_monotonic-sensors.frame.depth_sampled_monotonic,.01,places=6)
        rs.align.assert_called_once_with('color')
        rs.pipeline.assert_called_once()
        self.assertIn(unittest.mock.call('color', 640, 480, 'rgb8', 30), rs.config.return_value.enable_stream.call_args_list)
        rs.pipeline.return_value.stop.assert_called_once()


if __name__ == '__main__':
    unittest.main()
