"""Go2 protocol, cancellation and bounded-work regressions; no robot required."""
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from navgpt.planner.runner import EventSink
from navgpt.robot.api import Robot
from navgpt.robot.config import validate_config
from navgpt.robot.feedback import motion_summary
from navgpt.robot.go2 import Controller
from navgpt.robot.places import Places
from navgpt.robot.policy import tool_timeout_s
from navgpt.robot.sensors import Pose, Sensors
from navgpt.robot.ssh import Session
from navgpt.vla.prediction_queue import PredictionQueue, PredictionCancelled
from tests.test_go2_robot import config, frame, FakeSDK


class ReviewTests(unittest.TestCase):
    def test_go2_terminal_feedback_is_recognized_and_requires_confirmed_stop(self):
        with tempfile.TemporaryDirectory() as directory:
            sink = EventSink(Path(directory) / 'events.jsonl')
            try:
                for confirmed in (False, True):
                    sink.emit('tool_result', {'texts': [json.dumps(dict(ended=True, stop_confirmed=confirmed, success=False))]})
                    self.assertEqual(sink.last_step_result['episode_over'], confirmed)
                    self.assertFalse(sink.last_step_result['success'])
            finally:
                sink.close()

    def test_vla_result_retains_feedback_without_full_control_records(self):
        raw = dict(status='partial', reason='stalled', stop_confirmed=True,
                   moves=[dict(vx=.2)] * 5000,
                   trajectory=[dict(x=i/20, y=0) for i in range(5000)],
                   predictions=[dict(navigation=[[1, 0, 0]] * 8)] * 5)
        result = motion_summary(raw)
        self.assertNotIn('moves', result)
        self.assertNotIn('predictions', result)
        self.assertEqual(result['move_count'], 5000)
        self.assertEqual(result['prediction_count'], 5)
        self.assertLessEqual(len(result['trajectory']), 129)
        self.assertEqual(result['trajectory'][-1], [249.95, 0])
        self.assertEqual(raw['moves'][0], dict(vx=.2))

    def test_start_anchor_survives_implicit_and_explicit_reannotation(self):
        cfg = config()
        cfg['max_age_s'] = 5
        places = Places(cfg)
        places.begin(Pose(0, 0, 0, 1., 'odom'))
        places.append(Pose(.6, 0, 0, 2., 'odom'))
        for target in (None, 0):
            result = places.annotate(places.path[-1], 'Shelf', place=target)
            self.assertEqual(result['anchor'], [0, 0])
            self.assertEqual(places.plan(0)['goal'], [0, 0])
            self.assertEqual(places.labels[0]['anchor_path_index'], 0)

    def test_stationary_samples_deduplicate_without_false_discontinuity(self):
        cfg = config()
        places = Places(cfg)
        places.begin(Pose(0, 0, 0, 1., 'odom'))
        for i in range(1, 100):
            places.append(Pose(0, 0, 0, 1.+i*.1, 'odom'))
        self.assertEqual(len(places.path), 1)
        places.append(Pose(.03, 0, 0, 11., 'odom'))
        self.assertIsNone(places.error)
        self.assertEqual(len(places.path), 2)

    def test_graph_reuses_identical_path_version_and_invalidates_for_semantic_event(self):
        from navgpt.robot import places as module
        cfg = config()
        cfg['max_age_s'] = 5
        places = Places(cfg)
        places.begin(Pose(0, 0, 0, 1., 'odom'))
        with patch.object(module, 'derive_places', wraps=module.derive_places) as derive:
            places.listing()
            places.listing()
            self.assertEqual(derive.call_count, 1)
            places.append(Pose(2., 0, 0, 2., 'odom'))
            places.annotate(places.path[-1], 'Shelf')
            graph = places.graph(places.snapshot()[0])
            self.assertEqual(len(graph['nodes']), 2)
            count = derive.call_count
            places.listing()
            self.assertEqual(derive.call_count, count)

    def test_place_pages_keep_every_id_resolvable(self):
        cfg = config()
        cfg['place_snap_radius_m'] = .5
        cfg['max_age_s'] = 5
        places = Places(cfg)
        places.begin(Pose(0, 0, 0, 1., 'odom'))
        for i in range(1, 30):
            pose = Pose(float(i), 0, 0, i+1., 'odom')
            places.append(pose)
            places.annotate(pose, str(i))
        first = places.page()
        self.assertEqual(len(first['places']), 24)
        second = places.page(first['places_next_offset'])
        ids = [p['id'] for p in first['places'] + second['places']]
        self.assertEqual(len(ids), first['places_total'])
        self.assertEqual(places.plan(ids[-1])['went_to_place'], ids[-1])

    def test_removed_constraints_are_rejected_and_action_timeout_is_required(self):
        cfg = config()
        cfg['camera_enabled'] = False
        with self.assertRaisesRegex(ValueError, 'camera_enabled'):
            validate_config(cfg)
        cfg.pop('camera_enabled')
        cfg['turn_no_progress_timeout_s'] = 8.
        with self.assertRaisesRegex(ValueError, 'turn_no_progress_timeout_s'):
            validate_config(cfg)
        cfg.pop('turn_no_progress_timeout_s')
        cfg.pop('action_timeout_s')
        with self.assertRaisesRegex(ValueError, 'action_timeout_s'):
            validate_config(cfg)

    def test_tool_budget_tracks_config_and_accepts_vla_above_old_cap(self):
        cfg = config()
        cfg['action_timeout_s'] = 500
        validate_config(cfg)
        first = tool_timeout_s(cfg)
        cfg['action_timeout_s'] += 100
        self.assertGreaterEqual(tool_timeout_s(cfg), first+100)
        cfg['vla_enabled'] = False
        for key in list(cfg):
            if key.startswith('vla_') and key != 'vla_enabled':
                del cfg[key]
        validate_config(cfg)

    def test_feedback_recovery_uses_shared_frame_wait_deadline(self):
        cfg = config()
        cfg.update(period_s=.001, stop_hold_s=.003, stop_timeout_s=.03,
                   action_timeout_s=5., frame_timeout_s=.04)
        sensors = Sensors()
        sensors.pose = Pose(0, 0, 0, time.monotonic(), 'odom')
        sdk = FakeSDK(sensors)
        try:
            controller = Controller(sdk, sensors, cfg)
            started = time.monotonic()
            result = controller.execute(distance_m=1.)
            self.assertIn('feedback recovery timeout', result['reason'])
            self.assertLess(time.monotonic()-started, .5)
            self.assertFalse(sdk.moves)
        finally:
            sdk.close()

    def test_five_navigation_failures_end_only_current_instruction(self):
        cfg = config()
        cfg.update(period_s=.001, stop_hold_s=.003, stop_timeout_s=.03)
        sensors = Sensors()
        sensors.frame = frame()
        sensors.pose = Pose(0, 0, 0, time.monotonic(), 'odom')
        sdk = FakeSDK(sensors)
        controller = Controller(sdk, sensors, cfg)
        robot = Robot(controller, sensors)
        try:
            robot.call('go2__begin_task', dict(task_id='task'))
            with patch.object(robot, 'navigate_relative', side_effect=lambda _: dict(status='blocked', reason='obstacle')), \
                    patch.object(robot, 'attach_observation', side_effect=lambda result, **_: result):
                for i in range(5):
                    result = robot.call('go2__navigate_relative', dict(task_id='task', turn_deg=0, distance_m=1.))
                    robot.call('go2__observe_node', dict(task_id='task'))
                    self.assertEqual(result['consecutive_navigation_failures'], i+1)
                    self.assertEqual(controller.ended, i == 4)
            self.assertTrue(result['failure_limit_reached'])
            self.assertTrue(result['stop_confirmed'])
            self.assertFalse(result['success'])
        finally:
            robot.close()
            sdk.close()

    def test_ssh_write_backpressure_is_bounded_and_revokes_transport(self):
        source = 'import json,time; print(json.dumps(dict(event="ready")),flush=True); time.sleep(5)'
        with patch('navgpt.robot.ssh.ssh_command', return_value=[sys.executable, '-u', '-c', source]):
            session = Session({}, '', lambda _: None)
        try:
            session.wait_ready(2)
            started = time.monotonic()
            with self.assertRaisesRegex(TimeoutError, 'write timeout'):
                session.request('move', .04, payload='x'*1000000)
            self.assertLess(time.monotonic()-started, .5)
            self.assertIsNotNone(session.failure)
        finally:
            session.close()

    def test_ssh_lock_wait_is_included_in_request_timeout(self):
        source = 'import json,time; print(json.dumps(dict(event="ready")),flush=True); time.sleep(5)'
        with patch('navgpt.robot.ssh.ssh_command', return_value=[sys.executable, '-u', '-c', source]):
            session = Session({}, '', lambda _: None)
        try:
            session.wait_ready(2)
            session.rpc_lock.acquire()
            started = time.monotonic()
            with self.assertRaisesRegex(TimeoutError, 'lock timeout'):
                session.request('stop', .03)
            self.assertLess(time.monotonic()-started, .5)
            session.rpc_lock.release()
        finally:
            session.close()


class QueueTests(unittest.TestCase):
    def test_cancel_wakes_queued_requests_and_discards_active_result(self):
        queue = PredictionQueue()
        entered = threading.Event()
        results = []

        def waiting():
            entered.set()
            try:
                with queue.enter('task', 'queued', 2):
                    results.append('executed')
            except PredictionCancelled:
                results.append('cancelled')

        with self.assertRaises(PredictionCancelled):
            with queue.enter('task', 'active', 2):
                thread = threading.Thread(target=waiting)
                thread.start()
                self.assertTrue(entered.wait(1))
                queue.cancel('task', ['active', 'queued'])
                thread.join(.5)
                self.assertFalse(thread.is_alive())
        self.assertEqual(results, ['cancelled'])
        with queue.enter('task', 'reset', 1, reset=True):
            pass
        with queue.enter('task', 'fresh', 1):
            pass
        with self.assertRaises(PredictionCancelled):
            with queue.enter('task', 'queued', 1):
                self.fail('late cancelled request was admitted')

    def test_queued_request_expires_without_executing(self):
        queue = PredictionQueue()
        results = []
        def waiting():
            try:
                with queue.enter('task', 'expired', .03):
                    results.append('executed')
            except PredictionCancelled:
                results.append('expired')
        with queue.enter('other', 'active', 1):
            thread = threading.Thread(target=waiting)
            thread.start()
            thread.join(.3)
            self.assertFalse(thread.is_alive())
        self.assertEqual(results, ['expired'])
