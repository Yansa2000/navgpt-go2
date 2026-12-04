"""Feedback, source-time and VLA execution checks without robot hardware/GPU."""
from dataclasses import replace
import math
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest('Go2 feedback tests require the robot environment')

import tests.test_go2_robot as fixture
from navgpt.robot.sensors import Sensors, Pose, ClockMapper
from navgpt.robot.go2 import SDK, Controller, angle
from navgpt.robot.vla import VLABridge
from navgpt.robot.api import Robot
from tests.go2_vla_fixtures import accepted_info, cases


class SourceTimeTests(unittest.TestCase):
    def test_clock_duplicate_reset_and_delayed_delivery(self):
        clock = ClockMapper(.02, .5)
        self.assertAlmostEqual(clock.map(1., 100., 'device'), 99.98)
        self.assertIsNone(clock.map(1., 100.1, 'device'))
        self.assertAlmostEqual(clock.map(1.1, 100.3, 'device'), 100.08)
        with self.assertRaisesRegex(RuntimeError, 'reset'):
            clock.map(.5, 100.4, 'device')
        with self.assertRaisesRegex(RuntimeError, 'domain'):
            clock.map(1.2, 100.4, 'other')
        with self.assertRaisesRegex(RuntimeError, 'jump'):
            clock.map(10., 100.4, 'device')

    def sdk(self):
        cfg = fixture.config()
        sensors = Sensors(cfg)
        sdk = SDK.__new__(SDK)
        sdk._init_feedback(cfg, sensors)
        return sdk, sensors

    def state(self, sec=10, nano=0, x=10., y=20., yaw=math.pi/2):
        return SimpleNamespace(stamp=SimpleNamespace(sec=sec, nanosec=nano), position=[x,y,0],
                               imu_state=SimpleNamespace(rpy=[0,0,yaw]), velocity=[0,0,0],
                               yaw_speed=0., error_code=0)

    def test_sdk_callback_automatically_builds_startup_local_odometry(self):
        sdk, sensors = self.sdk()
        with patch('time.monotonic', return_value=1000.):
            sdk._state(self.state())
        self.assertEqual(sensors.pose.source, 'sdk')
        self.assertEqual((sensors.pose.x, sensors.pose.y, sensors.pose.yaw), (0.,0.,0.))
        with patch('time.monotonic', return_value=1000.1):
            sdk._state(self.state(nano=100_000_000, y=20.1))
        self.assertIsNone(sdk.fault)
        self.assertAlmostEqual(sensors.pose.x, .1)
        self.assertAlmostEqual(sensors.pose.y, 0.)
        self.assertAlmostEqual(sensors.pose.received, 1000.08)
        self.assertTrue(sensors.pose.frame_id.startswith('go2-odom-'))
        before = sdk.snapshot()['received']
        with patch('time.monotonic', return_value=1001.):
            sdk._state(self.state(nano=100_000_000, y=20.1))
        self.assertEqual(sdk.snapshot()['received'], before)
        self.assertEqual(len(sensors.history), 2)

    def test_sdk_clock_reset_and_pose_jump_invalidate_feedback(self):
        for second in (self.state(sec=9), self.state(nano=100_000_000, x=30)):
            sdk, sensors = self.sdk()
            with patch('time.monotonic', return_value=1000.):
                sdk._state(self.state())
            with patch('time.monotonic', return_value=1000.1):
                sdk._state(second)
            self.assertIsNone(sdk.snapshot())
            self.assertIsNotNone(sensors.error)

    def test_source_age_cannot_be_refreshed_by_reception(self):
        sensors = Sensors(fixture.config())
        sensors.frame = replace(fixture.frame(), sampled_monotonic=time.monotonic()-5)
        with self.assertRaisesRegex(RuntimeError, 'stale'):
            sensors.fresh(.3, require_pose=False)
        sensors.frame = replace(fixture.frame(), sampled_monotonic=time.monotonic()+5)
        with self.assertRaisesRegex(RuntimeError, 'stale'):
            sensors.fresh(.3, require_pose=False)

    def test_pair_interpolates_wrapped_yaw_with_bounded_uncertainty(self):
        cfg = fixture.config()
        cfg['odometry_source'] = 'external'
        sensors = Sensors(cfg)
        now = time.monotonic()
        sensors.update_odometry(0.,0.,math.radians(179), 'odom', now-.10, clock_error_s=.01)
        sensors.update_odometry(.10,0.,math.radians(-179), 'odom', now-.02, clock_error_s=.01)
        frame = replace(fixture.frame(), sampled_monotonic=now-.06, clock_error_s=.01)
        pose, method, error = sensors.pair(frame)
        self.assertEqual(method, 'interpolated')
        self.assertAlmostEqual(pose.x, .05, places=5)
        self.assertAlmostEqual(abs(pose.yaw), math.pi, places=5)
        self.assertLessEqual(error, cfg['pose_pair_max_error_s'])
        self.assertIsNone(sensors.pair(replace(frame, sampled_monotonic=now-2)))
        sensors.invalidate_pose()
        self.assertIsNone(sensors.pair(frame))

    def test_wireless_axes_and_keys_latch_takeover_even_after_release(self):
        for axes, keys in (([.2,0,0,0],0),([0,0,0,0],32),([float('nan'),0,0,0],0)):
            sdk, _ = self.sdk()
            sdk.takeover = threading.Event()
            sdk.takeover_handler = lambda reason: events.append(reason)
            sdk.takeover_reason = sdk.remote_received = None
            events = []
            sdk._remote(SimpleNamespace(lx=0,ly=0,rx=0,ry=0,keys=0))
            self.assertTrue(sdk.remote_ready())
            self.assertFalse(sdk.takeover.is_set())
            sdk._remote(SimpleNamespace(**dict(zip(('lx','ly','rx','ry'),axes)),keys=keys))
            sdk._remote(SimpleNamespace(lx=0,ly=0,rx=0,ry=0,keys=0))
            self.assertTrue(sdk.takeover.is_set())
            self.assertEqual(len(events),1)
            sdk.remote_received = time.monotonic()-10
            self.assertFalse(sdk.remote_ready())

    def test_external_input_cannot_override_sdk_odometry_source(self):
        sensors = Sensors(fixture.config())
        with self.assertRaisesRegex(ValueError, 'source'):
            sensors.update_odometry(0.,0.,0.,'external',time.monotonic())


class FeedbackSDK(SDK):
    """Simulated plant publishes measured state/frames independently of tool calls."""
    def __init__(self, sensors, speed_factor=1.):
        self._init_feedback(sensors.cfg, sensors)
        self.speed_factor = speed_factor
        self.velocity = self.yaw_speed = 0.
        self.x = self.y = self.yaw = 0.
        self.depth_sample_time = None
        self.moves, self.state = [], None
        self.mutex = threading.Lock()
        self.quit = threading.Event()
        self.thread = threading.Thread(target=self.publish, daemon=True)
        self.thread.start()

    def publish(self):
        previous = time.monotonic()
        while not self.quit.wait(.002):
            now = time.monotonic()
            dt, previous = min(.02, now-previous)*self.speed_factor, now
            with self.mutex:
                self.yaw = angle(self.yaw+self.yaw_speed*dt)
                self.x += self.velocity*math.cos(self.yaw)*dt
                self.y += self.velocity*math.sin(self.yaw)*dt
                self.state = dict(received=now, sampled_monotonic=now-.001, velocity=[self.velocity*self.speed_factor,0,0],
                                  yaw_speed=self.yaw_speed*self.speed_factor, rpy=[0,0,self.yaw], error_code=0)
                self.sensors.update_odometry(self.x,self.y,self.yaw,'test-odom',now-.001, source='sdk')
            with self.sensors.lock:
                frame = self.sensors.frame or fixture.frame()
                self.sensors.frame = replace(frame, received=now, sampled_monotonic=now-.001,
                                             depth_sampled_monotonic=self.depth_sample_time or now-.001)

    def snapshot(self):
        with self.mutex:
            return self.state

    def move(self, vx, yaw):
        with self.mutex:
            self.velocity, self.yaw_speed = vx, yaw
            self.moves.append((vx,yaw))

    def stop(self):
        with self.mutex:
            self.velocity = self.yaw_speed = 0.
        return 0

    def close(self):
        self.quit.set()
        self.thread.join(timeout=1)


class VLABridgeTests(unittest.TestCase):
    def setUp(self):
        self.cfg = fixture.config()
        self.cfg.update(period_s=.002, max_age_s=.5, stop_hold_s=.005, stop_timeout_s=.15,
                        frame_timeout_s=.3, vla_call_timeout_s=7., vla_max_cycles=1,
                        max_velocity_mps=1., max_yaw_rps=4., action_timeout_s=5.,
                        position_tolerance_m=.015, rotation_clearance_confirmed=True)
        self.sensors = Sensors(self.cfg)
        self.sdk = FeedbackSDK(self.sensors)
        self.addCleanup(self.sdk.close)
        self.c = Controller(self.sdk,self.sensors,self.cfg)
        self.bridge = VLABridge(self.c, {'view_num':1,'url':'http://unused','model_path':'/test/model'})
        self.robot = Robot(self.c,self.sensors,self.bridge)
        self.addCleanup(self.robot.close)
        self.robot.call('go2__begin_task', {'task_id':'task'})
        self.requests = []
        self.navigation = [[i*.125,0.,0.] for i in range(8)]
        self.patch = patch.object(self.bridge,'request',side_effect=self.request)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        deadline = time.monotonic()+1
        while self.sensors.pose is None and time.monotonic() < deadline:
            time.sleep(.001)
        self.assertIsNotNone(self.sensors.pose)

    def request(self, endpoint, data=None):
        self.requests.append((endpoint,data))
        if endpoint == '/info':
            return accepted_info()
        if endpoint == '/cancel':
            return dict(cancelled=True)
        if endpoint == '/reset':
            return dict(status='reset complete')
        self.assertEqual(endpoint,'/predict')
        self.assertEqual(set(k for k in data if k.startswith('rgb_')), {'rgb_front'})
        self.assertFalse(self.sdk.velocity)
        return dict(navigation=self.navigation, request_id=data['request_id'],task_id=data['task_id'],
                    reference=data['reference'],waypoint_frame='camera_forward_left',waypoint_units='metres_radians')

    def navigate(self):
        return self.robot.call('go2__navigate_by_instruction', {'task_id':'task','instruction':'向前到门口'})

    def test_relative_turn_enforces_minimum_in_both_directions(self):
        self.cfg['turn_yaw_gain'] = 2.0
        for requested in (1.0, -1.0, 0.0):
            with self.subTest(requested=requested):
                self.c.heartbeat()
                result = self.robot.call('go2__navigate_relative', dict(task_id='task', turn_deg=requested, distance_m=0.0))
                self.assertEqual(result['status'], 'succeeded', result['reason'])
                actual = result['actual_turn_deg']
                if requested:
                    self.assertGreaterEqual(math.copysign(1.0, requested) * actual,
                                            self.cfg['relative_min_turn_deg'])
                else:
                    self.assertEqual(actual, 0.0)

    def test_old_depth_delivered_after_turn_never_authorizes_forward(self):
        self.cfg['frame_timeout_s'] = .035
        self.cfg['max_age_s'] = 3.
        self.sdk.depth_sample_time = time.monotonic()-.01
        out = self.robot.call('go2__navigate_relative',dict(task_id='task',turn_deg=10.,distance_m=.1))
        self.assertEqual(out['status'],'partial',out)
        self.assertIn('depth sampled after turn',out['reason'])
        self.assertTrue(any(yaw for _,yaw in self.sdk.moves))
        self.assertFalse(any(vx for vx,_ in self.sdk.moves))
        self.assertTrue(out['stop_confirmed'])

    def test_new_source_depth_releases_forward_after_turn(self):
        out = self.robot.call('go2__navigate_relative',dict(task_id='task',turn_deg=10.,distance_m=.1))
        self.assertEqual(out['status'],'succeeded',out['reason'])
        self.assertTrue(any(vx for vx,_ in self.sdk.moves))

    def test_manual_takeover_discards_prediction_and_explicit_resume_rotates_owner(self):
        entered, release = threading.Event(), threading.Event()
        original = self.request
        def delayed(endpoint,data=None):
            if endpoint == '/predict':
                entered.set()
                release.wait(timeout=1)
            return original(endpoint,data)
        self.bridge.request.side_effect = delayed
        results = []
        worker = threading.Thread(target=lambda: results.append(self.navigate()))
        worker.start()
        self.assertTrue(entered.wait(timeout=1))
        out = self.robot.call('go2__manual_takeover',{'source':'operator application'})
        self.assertTrue(out['locked'])
        worker.join(timeout=.5)
        self.assertFalse(worker.is_alive())
        self.assertEqual(results[0]['status'],'cancelled')
        self.assertIn('manual takeover',results[0]['reason'])
        release.set()
        time.sleep(.03)
        self.c.heartbeat()
        self.c.execute(0, .1)
        self.assertFalse(self.sdk.moves)
        self.assertTrue(self.c.locked)
        with self.assertRaises(ValueError):
            self.robot.call('go2__begin_task',{'task_id':'next'})
        self.assertFalse(self.robot.monitor('task', image=False)['ended'])
        self.assertEqual(self.robot.call('go2__terminate_episode', {'task_id':'task'})['status'], 'cancelled')
        self.c.takeover_stop.join(timeout=.5)
        self.robot.call('go2__resume_task', {'task_id':'task','new_task_id':'next'})
        with self.assertRaisesRegex(ValueError, 'ownership'):
            self.robot.call('go2__navigate_relative', {'task_id':'task','turn_deg':0,'distance_m':.1})
        self.assertIsNone(self.robot.monitor('next', image=False)['takeover_reason'])
        self.assertTrue(self.robot.health()['motion_ready'])
        resumed = self.robot.call('go2__navigate_relative',
                                  dict(task_id='next', turn_deg=0., distance_m=.05))
        self.assertEqual(resumed['status'], 'succeeded', resumed['reason'])

    def test_wireless_takeover_during_relative_motion_stops_and_latches(self):
        self.sdk.cfg = self.cfg
        self.sdk.takeover = threading.Event()
        self.sdk.takeover_handler = self.c.manual_takeover
        self.sdk.takeover_reason = self.sdk.remote_received = None
        results = []
        worker = threading.Thread(target=lambda: results.append(self.c.execute(0, 100)))
        worker.start()
        deadline = time.monotonic()+1
        while not self.sdk.moves and time.monotonic() < deadline:
            time.sleep(.002)
        self.assertTrue(self.sdk.moves)
        SDK._remote(self.sdk,SimpleNamespace(lx=.5,ly=0,rx=0,ry=0,keys=0))
        worker.join(timeout=.5)
        self.assertFalse(worker.is_alive())
        before = len(self.sdk.moves)
        SDK._remote(self.sdk,SimpleNamespace(lx=0,ly=0,rx=0,ry=0,keys=0))
        self.c.heartbeat()
        self.c.execute(0, .1)
        self.assertEqual(before,len(self.sdk.moves))
        self.assertEqual(results[0]['status'],'cancelled')
        self.assertTrue(results[0]['stop_confirmed'])
        self.assertEqual(self.sdk.velocity,0.)
        self.c.takeover_stop.join(timeout=.5)
        SDK._remote(self.sdk,SimpleNamespace(lx=.5,ly=0,rx=0,ry=0,keys=0))
        with self.assertRaisesRegex(RuntimeError, 'last wireless input was active'):
            self.robot.call('go2__resume_task', {'task_id':'task','new_task_id':'next'})
        self.assertTrue(self.c.cancelled.is_set())
        SDK._remote(self.sdk, SimpleNamespace(lx=0, ly=0, rx=0, ry=0, keys=0))
        self.sdk.remote_received -= 10
        self.cfg['require_remote_feedback'] = True
        with self.assertRaisesRegex(RuntimeError, 'required wireless feedback is stale'):
            self.robot.call('go2__resume_task', {'task_id':'task','new_task_id':'next'})
        self.cfg['require_remote_feedback'] = False
        self.robot.call('go2__resume_task', {'task_id':'task','new_task_id':'next'})
        self.assertFalse(self.c.cancelled.is_set())

    def test_completed_instruction_allows_new_owner_but_cancelled_instruction_does_not(self):
        stopped = self.robot.call('go2__terminate_episode', {'task_id': 'task'})
        self.assertTrue(stopped['ready_for_next_instruction'])
        self.robot.call('go2__resume_task', {'task_id': 'task', 'new_task_id': 'second'})
        self.assertFalse(self.c.ended)
        result = self.robot.call('go2__navigate_relative',
                                 dict(task_id='second', turn_deg=0., distance_m=.05))
        self.assertEqual(result['status'], 'succeeded', result['reason'])
        self.robot.call('go2__cancel_motion', {'task_id': 'second'})
        stopped = self.robot.call('go2__terminate_episode', {'task_id': 'second'})
        self.assertFalse(stopped['ready_for_next_instruction'])
        with self.assertRaisesRegex(RuntimeError, 'no suspended or completed task'):
            self.robot.call('go2__resume_task', {'task_id': 'second', 'new_task_id': 'third'})

    def test_missing_acceptance_blocks_vla_before_reset_or_prediction(self):
        original = self.request
        def unaccepted(endpoint,data=None):
            reply = original(endpoint,data)
            if endpoint == '/info':
                reply['acceptance'] = None
            return reply
        self.bridge.request.side_effect = unaccepted
        out = self.navigate()
        self.assertIn('acceptance',out['reason'])
        self.assertEqual([r[0] for r in self.requests],['/info'])
        self.assertFalse(self.sdk.moves)

    def test_single_forward_prediction_reaches_feedback_controller(self):
        out = self.navigate()
        self.assertEqual(out['status'],'succeeded',{k:out[k] for k in ('status','reason')})
        self.assertTrue(out['stop_confirmed'])
        self.assertEqual(out['cycles'],1)
        self.assertEqual(out['vla_request_count'], 1)
        self.assertEqual(out['vla_inference_times_s'], [])  # Old services have no timing telemetry.
        self.assertEqual(out['no_progress_count'], 0)
        self.assertTrue(out['continuation_required'])
        self.assertGreater(self.sensors.pose.x,.09)
        self.assertLess(self.sensors.pose.x,.14)
        self.assertTrue(self.sdk.moves)
        self.assertFalse(any(yaw for _, yaw in self.sdk.moves))
        self.assertTrue(fixture.motion_record(self.robot)['predictions'][0]['reference']['pose'])
        self.assertIn('observation',out)
        self.assertFalse(self.c.ended)
        self.assertEqual([r[0] for r in self.requests], ['/info','/reset','/predict'])

    def test_vla_service_durations_survive_robot_feedback_compaction(self):
        original = self.request
        def timed_reply(endpoint, data=None):
            reply = original(endpoint, data)
            if endpoint == '/predict':
                reply.update(inference_duration_s=.25, model_duration_s=.1)
            return reply
        self.bridge.request.side_effect = timed_reply
        out = self.navigate()
        self.assertEqual(out['vla_request_count'], 1)
        self.assertEqual(out['vla_inference_times_s'], [.25])
        self.assertEqual(out['vla_model_times_s'], [.1])

    def test_farther_waypoint_is_used_without_translation_cap(self):
        self.cfg.update(vla_waypoint_index=3)
        result = self.navigate()
        self.assertEqual(result['status'], 'succeeded', result.get('reason'))
        self.assertTrue(result['stop_confirmed'])
        self.assertGreater(self.sensors.pose.x, .35)
        self.assertLess(self.sensors.pose.x, .40)
        self.assertEqual(fixture.motion_record(self.robot)['predictions'][0]['waypoint_index'], 3)
        self.assertEqual(fixture.motion_record(self.robot)['predictions'][0]['navigation'], self.navigation)

    def test_vla_short_waypoint_uses_velocity_floor_and_stops(self):
        self.cfg.update(max_velocity_mps=.3, vla_position_gain=2.,
                        vla_min_velocity_mps=.2)
        result = self.navigate()
        self.assertEqual(result['status'], 'succeeded', result.get('reason'))
        self.assertTrue(result['stop_confirmed'])
        forward = [row['vx'] for row in fixture.motion_record(self.robot)['moves'] if row['vx'] > 0]
        self.assertTrue(forward)
        self.assertGreaterEqual(min(forward), .2)
        self.assertLessEqual(max(forward), .3)
        self.assertAlmostEqual(self.sensors.pose.x, .125, delta=.02)

    def test_model_stop_is_only_a_suggestion(self):
        self.navigation = [[0.,0.,0.]]*8
        out = self.navigate()
        self.assertTrue(out['vla_stop_suggested'],out)
        self.assertTrue(out['stop_confirmed'])
        self.assertFalse(self.sdk.moves)
        self.assertFalse(self.c.ended)

    def test_expired_prediction_is_discarded_without_motion(self):
        original = self.request
        def delayed(endpoint,data=None):
            if endpoint == '/predict':
                time.sleep(.05)
            return original(endpoint,data)
        self.cfg['vla_prediction_max_age_s'] = .01
        self.bridge.request.side_effect = delayed
        out = self.navigate()
        self.assertEqual(out['status'],'failed',out)
        self.assertIn('expired',out['reason'])
        self.assertFalse(self.sdk.moves)
        time.sleep(.06)
        self.assertFalse(self.sdk.moves)

    def test_cancel_interrupts_inference_and_late_reply_never_moves(self):
        entered, release = threading.Event(), threading.Event()
        original = self.request
        def delayed(endpoint,data=None):
            if endpoint == '/predict':
                entered.set()
                release.wait(timeout=1)
            return original(endpoint,data)
        self.bridge.request.side_effect = delayed
        result = []
        worker = threading.Thread(target=lambda: result.append(self.navigate()))
        worker.start()
        self.assertTrue(entered.wait(timeout=1))
        self.robot.call('go2__cancel_motion',{'task_id':'task'})
        worker.join(timeout=.5)
        self.assertFalse(worker.is_alive())
        self.assertEqual(result[0]['status'],'cancelled')
        cancelled = [data for endpoint, data in self.requests if endpoint == '/cancel']
        self.assertEqual(len(cancelled), 1)
        self.assertEqual(cancelled[0]['task_id'], 'task')
        self.assertTrue(cancelled[0]['request_ids'])
        self.assertIsNone(self.bridge.session)
        release.set()
        time.sleep(.03)
        self.assertFalse(self.sdk.moves)

    def test_relative_request_preempts_vla_inference_and_discards_late_reply(self):
        entered, release = threading.Event(), threading.Event()
        original = self.request
        def delayed(endpoint, data=None):
            if endpoint == '/predict':
                entered.set()
                release.wait(2)
            return original(endpoint, data)
        self.bridge.request.side_effect = delayed
        result = []
        worker = threading.Thread(target=lambda: result.append(self.navigate()))
        worker.start()
        try:
            self.assertTrue(entered.wait(1))
            replacement = self.robot.call('go2__navigate_relative',
                                          dict(task_id='task', turn_deg=0, distance_m=.15))
            worker.join(1)
            self.assertFalse(worker.is_alive())
            self.assertEqual(result[0]['status'], 'cancelled', result)
            self.assertIn('superseded', result[0]['reason'])
            self.assertEqual(replacement['status'], 'succeeded', replacement)
            before = len(self.sdk.moves)
        finally:
            release.set()
            worker.join(1)
        time.sleep(.03)
        self.assertEqual(len(self.sdk.moves), before)
        self.assertFalse(self.c.cancelled.is_set())
        self.assertIsNone(self.bridge.session)
        self.assertTrue(any(endpoint == '/cancel' for endpoint, _ in self.requests))

    def test_wrong_reference_and_backward_prediction_never_execute(self):
        original = self.request
        def wrong(endpoint,data=None):
            reply = original(endpoint,data)
            if endpoint == '/predict':
                reply['request_id'] = 'old'
            return reply
        self.bridge.request.side_effect = wrong
        out = self.navigate()
        self.assertIn('reference',out['reason'])
        self.assertFalse(self.sdk.moves)
        self.bridge.request.side_effect = original
        self.navigation = [[-i*.125,0.,0.] for i in range(8)]
        out = self.navigate()
        self.assertEqual(out['status'],'blocked',out)
        self.assertIn('backward',out['reason'])
        self.assertFalse(self.sdk.moves)

    def test_vla_prefix_ignores_geometric_obstacle_depth(self):
        with self.sensors.lock:
            self.sensors.frame = replace(self.sensors.frame,depth=np.full((12,16),.4))
        out = self.navigate()
        self.assertEqual(out['status'],'succeeded',out)
        self.assertTrue(self.sdk.moves)
        self.assertTrue(out['stop_confirmed'])

    def test_vla_prediction_over_real_http_reaches_robot_controller(self):
        try:
            from werkzeug.serving import make_server
            from tests.test_vla_service_views import FakeAgent
        except ImportError:
            self.skipTest('HTTP VLA integration requires the VLA service environment')
        from navgpt.vla.api import NavGPTVLAService, create_app
        agent = FakeAgent(1)
        app = create_app(NavGPTVLAService(agent),{'view_num':1,'model_path':'/test/model','require_acceptance':True},
                         checkpoint_validation={'format':'fake-test-only'})
        from tests.test_vla_service_views import encoded
        response = app.test_client().post('/acceptance',json=dict(cases=cases(encoded),waypoint_scale=[1.,1.,1.]))
        self.assertTrue(response.get_json()['passed'],response.get_json())
        agent.calls.clear()
        server = make_server('127.0.0.1',0,app)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        self.patch.stop()
        self.bridge.url = 'http://127.0.0.1:'+str(server.server_port)
        try:
            result = self.navigate()
            self.assertEqual(result['status'],'succeeded',result['reason'])
            self.assertTrue(result['stop_confirmed'])
            self.assertTrue(self.sdk.moves)
            self.assertEqual(len(agent.calls),1)
            self.assertEqual(len(agent.rgb_lists),1)
        finally:
            server.shutdown()
            worker.join(timeout=1)
            server.server_close()

    def test_small_turn_reaches_minimum_in_both_directions(self):
        self.cfg.update(vla_min_turn_deg=15.0, turn_yaw_gain=2.0, vla_position_gain=2.0)
        for direction in (1, -1):
            with self.subTest(direction=direction):
                self.navigation = [[i*.125, direction*i*.01, 0.] for i in range(8)]
                start_yaw = self.sensors.pose.yaw
                self.c.heartbeat()
                result = self.navigate()
                self.assertEqual(result['status'], 'succeeded', result['reason'])
                actual_turn = angle(self.sensors.pose.yaw - start_yaw)
                self.assertGreaterEqual(direction * math.degrees(actual_turn), 15.0)

    def test_large_lateral_prediction_executes_only_bounded_turn_then_replans(self):
        self.navigation = [[0.,i*.125,0.] for i in range(8)]
        result = self.navigate()
        self.assertEqual(result['status'],'succeeded',result['reason'])
        self.assertGreater(self.sensors.pose.yaw,.4)
        self.assertLessEqual(self.sensors.pose.yaw,self.cfg['vla_max_turn_rad']+.03)
        self.assertTrue(all(vx == 0 for vx,_ in self.sdk.moves))
        self.assertTrue(result['continuation_required'])

    def test_null_turn_limit_runs_full_predicted_turn_and_forward(self):
        self.cfg.update(vla_max_turn_rad=None, confirm_motion_stop=False,
                        turn_yaw_gain=4., min_turn_yaw_rps=.35)
        self.navigation = [[0., i * .125, 0.] for i in range(8)]
        out = self.navigate()
        self.assertEqual(out['status'], 'succeeded', out.get('reason'))
        self.assertGreater(out['actual_turn_deg'], 85.)
        self.assertTrue(any(move['vx'] > 0 for move in fixture.motion_record(self.robot)['moves']))
        self.assertTrue(out['stop_command_sent'])
        self.assertIsNone(out['stop_confirmed'])

    def test_stalled_vla_turn_replans_from_a_new_post_stop_frame(self):
        self.cfg.update(turn_no_progress_timeout_s=.08, turn_progress_min_deg=2.)
        self.navigation = [[0., i*.125, 0.] for i in range(8)]
        move = self.sdk.move
        stop_times = []
        stop = self.c.motion_stop
        def record_stop(deadline=None):
            result = stop(deadline)
            stop_times.append(time.monotonic())
            self.assertTrue(result['stop_confirmed'])
            return result

        def limit_turn(vx, yaw):
            move(vx, 0. if yaw and self.sensors.pose.yaw >= .08 else yaw)

        def predict(endpoint, data=None):
            if endpoint == '/predict' and any(name == '/predict' for name, _ in self.requests):
                self.navigation = [[i*.125, 0., 0.] for i in range(8)]
            return self.request(endpoint, data)

        with patch.object(self.sdk, 'move', side_effect=limit_turn), \
                patch.object(self.c, 'motion_stop', side_effect=record_stop), \
                patch.object(self.bridge.request, 'side_effect', predict):
            result = self.navigate()

        self.assertEqual(result['status'], 'succeeded', result['reason'])
        self.assertEqual(result['cycles'], 1)
        first, second = fixture.motion_record(self.robot)['predictions']
        self.assertIn('no turn progress', first['motion_reason'])
        self.assertEqual(result['no_progress_count'], 1)
        self.assertGreater(second['reference']['sampled_monotonic'], stop_times[0])
        self.assertGreater(second['reference']['pose']['yaw'], first['reference']['pose']['yaw'] + .05)
        self.assertTrue(any(vx > 0 for vx, _ in self.sdk.moves))

    def test_repeated_vla_turn_stall_returns_partial_without_forward_motion(self):
        self.cfg.update(turn_no_progress_timeout_s=.03, turn_progress_min_deg=2.)
        self.navigation = [[0., i*.125, 0.] for i in range(8)]
        with patch.object(self.sdk, 'move', return_value=0):
            result = self.navigate()
        self.assertEqual(result['status'], 'partial')
        self.assertTrue(result['stop_confirmed'])
        self.assertEqual(result['cycles'], 0)
        self.assertEqual(len(fixture.motion_record(self.robot)['predictions']), 2)
        self.assertEqual(result['no_progress_count'], 2)
        self.assertTrue(all(move['vx'] == 0 for move in fixture.motion_record(self.robot)['moves']))

    def test_pose_drift_discards_prediction(self):
        original = self.request
        def drift(endpoint,data=None):
            if endpoint == '/predict':
                with self.sdk.mutex:
                    self.sdk.x += .04
                time.sleep(.02)
            return original(endpoint,data)
        self.bridge.request.side_effect = drift
        result = self.navigate()
        self.assertIn('moved',result['reason'])
        self.assertFalse(self.sdk.moves)

    def test_relative_also_executes_through_robot_service(self):
        before = self.sensors.pose.x
        out = self.robot.call('go2__navigate_relative',{'task_id':'task','turn_deg':0.,'distance_m':.10})
        self.assertEqual(out['status'],'succeeded',{k:out[k] for k in ('status','reason')})
        self.assertGreater(self.sensors.pose.x,before+.07)
        self.assertTrue(out['stop_confirmed'])


if __name__ == '__main__':
    unittest.main()
