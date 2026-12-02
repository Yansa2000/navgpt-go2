"""SSH feedback and avoidance protocol regressions, without a robot or network."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
import unittest
from collections import deque
import threading
from unittest.mock import Mock, patch

from navgpt.robot.config import validate_config
from navgpt.robot.sensors import Sensors
from navgpt.robot.ssh import SSHSDK, Session, remote_path
from navgpt.robot import ssh_capture, ssh_remote
from navgpt.robot.avoidance import AvoidanceMotion, MoveError
from tests.test_go2_robot import config


class SSHFeedbackTests(unittest.TestCase):
    def sdk(self):
        cfg = config()
        sensors = Sensors(cfg)
        sdk = SSHSDK.__new__(SSHSDK)
        sdk._init_feedback(cfg, sensors)
        sdk.offset, sdk.clock_error, sdk.sequence = -8000., .01, 0
        sdk.clock_calibrated_at = None
        sdk.options = dict(clock_drift_ppm=0.)
        sdk.clock_session = Mock()
        sdk.session = Mock()
        return sdk, sensors

    def sample(self, sequence=1, source=100., remote=9000., x=10.):
        sec = int(source)
        return dict(protocol=1, sequence=sequence, pc_receive_monotonic_s=remote,
                    source_stamp_sec=sec, source_stamp_nanosec=round((source-sec)*1e9),
                    position_m=[x, 20., 0.], rpy_rad=[0., 0., 0.],
                    velocity_raw_mps=[0., 0., 0.], yaw_speed_radps=0., error_code=0)

    def test_battery_feedback_supports_old_streams_and_tracks_age(self):
        sdk, _ = self.sdk()
        with patch('navgpt.robot.ssh.time.monotonic', return_value=1000.):
            sdk.ingest(self.sample())
            self.assertIsNone(sdk.battery_snapshot()['battery_percent'])
            sdk.ingest(dict(self.sample(sequence=2, source=100.1, remote=9000.1),
                            battery_percent=0, battery_receive_monotonic_s=8998.))
            self.assertEqual(sdk.battery_snapshot(), dict(battery_percent=0, battery_age_s=2.))
            sdk.ingest(dict(self.sample(sequence=3, source=100.2, remote=9000.2),
                            battery_percent=101, battery_receive_monotonic_s=9000.))
            self.assertEqual(sdk.battery_snapshot()['battery_percent'], 0)

    def test_control_status_expires_independently_of_optional_wireless_feedback(self):
        sdk, _ = self.sdk()
        sdk.read_only = sdk.check_only = False
        sdk.session.failure = None
        sdk.cfg.update(require_remote_feedback=False, remote_max_age_s=.5)
        sdk.control_available = True
        sdk.control_received = 999.7
        with patch('navgpt.robot.ssh.time.monotonic', return_value=1000.):
            self.assertTrue(sdk.control_ready())
            sdk.control_received = 999.4
            self.assertFalse(sdk.control_ready())
            with self.assertRaisesRegex(RuntimeError, 'SSH onboard control status stale'):
                sdk.move(.1, 0.)
            sdk.control_received = 999.7
            sdk.cfg['require_remote_feedback'] = True
            self.assertIn('required wireless feedback', sdk.control_unavailable_reason())
        sdk.session.request.assert_not_called()

    def test_watchdog_latches_control_fault_and_preserves_pose_feedback(self):
        sdk, sensors = self.sdk()
        sdk.read_only = False
        sdk.session.failure = None
        with patch('navgpt.robot.ssh.time.monotonic', return_value=1000.):
            sdk.ingest(self.sample())
        pose = sensors.pose
        sdk._event(dict(event='fault', reason='command timeout=True',
                        command_age_s=.505526, deadman_s=.5))
        self.assertIn('command_age_s=0.505526', sdk.control_unavailable_reason())
        self.assertIs(sensors.pose, pose)
        self.assertIsNotNone(sdk.snapshot())
        self.assertIsNone(sensors.error)
        sdk._fail('SSH pose stream closed')
        self.assertIsNone(sdk.snapshot())
        self.assertIsNone(sensors.pose)

    def test_capture_reports_eviction_and_keeps_control_channel_independent(self):
        sdk, _ = self.sdk()
        sdk.cfg['turn_diagnostics'] = True
        sdk.capture_session = SimpleNamespace(ready=True, failure=None)
        sdk.capture_error = None
        sdk.capture_lock = threading.Lock()
        sdk.capture_samples = deque(maxlen=2)
        sdk.capture_sequence = 0
        sdk._capture_event(dict(event='capture', kind='state', yaw_speed=.01))
        cursor = sdk.capture_since(None)['next_cursor']
        sdk.record_capture(dict(kind='move', vyaw=.3))
        sdk._capture_event(dict(event='capture', kind='sport_request', api_id=1008))
        sdk._capture_event(dict(event='capture', kind='state', yaw_speed=.02))
        batch = sdk.capture_since(cursor)
        self.assertEqual((batch['next_cursor'], batch['dropped'], batch['ready']), (4, 1, True))
        self.assertEqual([row['kind'] for row in batch['samples']], ['sport_request', 'state'])
        self.assertNotIn('event', batch['samples'][0])
        sdk.capture_session.failure = 'capture disconnected'
        self.assertEqual(sdk.capture_since(4)['error'], 'capture disconnected')
        self.assertIsNone(sdk.fault)

    def test_onboard_capture_preserves_imu_and_foot_feedback(self):
        imu = SimpleNamespace(rpy=[0., 0., .4], gyroscope=[0., 0., .03], quaternion=[1., 0., 0., 0.])
        state = SimpleNamespace(
            imu_state=imu, stamp=SimpleNamespace(sec=5, nanosec=8), position=[0., 0., .3],
            velocity=[0., 0., 0.], yaw_speed=.025, mode=0, gait_type=0, error_code=100,
            progress=float('nan'), body_height=.3, foot_force=[4, 5, 6, 7],
            foot_position_body=[.1] * 12, foot_speed_body=[.2] * 12, range_obstacle=[1.] * 4)
        sample = ssh_capture.sport_state(state)
        self.assertEqual(sample['gyroscope'][2], .03)
        self.assertEqual(sample['source_stamp'], dict(sec=5, nanosec=8))
        self.assertEqual(sample['foot_force'], [4, 5, 6, 7])
        self.assertEqual(sample['foot_speed_body'], [.2] * 12)
        self.assertIsNone(sample['progress'])
        json.dumps(sample, allow_nan=False)

    def test_motor_telemetry_preserves_joint_positions_and_invalid_readings(self):
        motors = [SimpleNamespace(q=.5, tau_est=1.2, mode=1),
                  SimpleNamespace(q=float('nan'), tau_est=-.4, mode=0)]
        self.assertEqual(ssh_capture.joint_sample(motors, ('q', 'tau_est', 'mode')),
                         {'q': [.5, None], 'tau_est': [1.2, -.4], 'mode': [1, 0]})

    def test_remote_clock_maps_to_existing_local_odometry(self):
        sdk, sensors = self.sdk()
        with patch('navgpt.robot.ssh.time.monotonic', return_value=1000.):
            sdk.ingest(dict(self.sample(), mode=3, gait_type=2))
        self.assertEqual((sdk.snapshot()["mode"], sdk.snapshot()["gait_type"]), (3, 2))
        self.assertEqual(sensors.pose.x, 0.)
        self.assertAlmostEqual(sensors.pose.received, 999.98)
        self.assertAlmostEqual(sensors.pose.clock_error_s, .03)
        with patch('navgpt.robot.ssh.time.monotonic', return_value=1000.1):
            sdk.ingest(self.sample(2, 100.1, 9000.1, 10.1))
        self.assertAlmostEqual(sensors.pose.x, .1)
        self.assertEqual(sensors.pose.source, 'sdk')

    def test_nonzero_status_preserves_ssh_odometry_and_raw_code(self):
        sdk, sensors = self.sdk()
        with patch('navgpt.robot.ssh.time.monotonic', return_value=1000.):
            sdk.ingest(dict(self.sample(), error_code=100))
        first_pose = sensors.pose
        self.assertIsNotNone(first_pose)
        with patch('navgpt.robot.ssh.time.monotonic', return_value=1000.1):
            sdk.ingest(dict(self.sample(2, 100.1, 9000.1, 10.1), error_code=100))
        self.assertEqual(sensors.pose.frame_id, first_pose.frame_id)
        self.assertAlmostEqual(sensors.pose.x, .1)
        self.assertEqual(sdk.snapshot()['error_code'], 100)

    def test_buffered_old_sample_is_dropped_and_fresh_feedback_recovers(self):
        sdk, sensors = self.sdk()
        with patch('navgpt.robot.ssh.time.monotonic', return_value=1000.):
            sdk.ingest(self.sample())
        original = sensors.pose
        with patch('navgpt.robot.ssh.time.monotonic', return_value=1002.):
            sdk.ingest(self.sample(2, 100.1, 9000.1))
        self.assertIn('stale', sdk.pose_rejection)
        self.assertIs(sensors.pose, original)
        self.assertIsNone(sdk.fault)
        self.assertIsNone(sensors.error)
        with self.assertRaisesRegex(ValueError, 'sequence'):
            sdk.ingest(self.sample(2, 100.1, 9000.1))
        with patch('navgpt.robot.ssh.time.monotonic', return_value=1002.01):
            sdk.ingest(self.sample(3, 102., 9002.))
        self.assertGreater(sensors.pose.received, original.received)
        self.assertEqual(sensors.pose.frame_id, original.frame_id)
        self.assertIsNone(sdk.pose_rejection)

    def test_null_feedback_is_rejected(self):
        sdk, _ = self.sdk()
        sample = self.sample()
        sample['position_m'][0] = None
        with patch('navgpt.robot.ssh.time.monotonic', return_value=1000.):
            with self.assertRaisesRegex(ValueError, 'numeric'):
                sdk.ingest(sample)

    def test_calibration_overlap_waits_for_newer_sample_time(self):
        sdk, sensors = self.sdk()
        with patch('navgpt.robot.ssh.time.monotonic', return_value=1000.):
            sdk.ingest(self.sample())
        original = sdk.snapshot()['sampled_monotonic']
        sdk.offset -= .003
        with patch('navgpt.robot.ssh.time.monotonic', return_value=1000.002):
            sdk.ingest(self.sample(2, 100.002, 9000.002))
        self.assertEqual(sdk.snapshot()['sampled_monotonic'], original)
        with patch('navgpt.robot.ssh.time.monotonic', return_value=1000.004):
            sdk.ingest(self.sample(3, 100.004, 9000.004))
        self.assertGreater(sensors.pose.received, original)

    def test_config_and_shell_path(self):
        cfg = config()
        cfg.update(transport='ssh', ssh=dict(host='unitree@192.168.100.100'))
        validate_config(cfg)
        cfg['ssh']['host'] = '-oProxyCommand=bad'
        with self.assertRaisesRegex(ValueError, 'host'):
            validate_config(cfg)
        self.assertEqual(remote_path('~/a b'), '"$HOME"/\'a b\'')

    def test_connection_failure_identifies_host_and_wired_route(self):
        cfg = config()
        cfg.update(transport='ssh', ssh=dict(host='unitree@192.168.123.18'))
        def fail_master(command, **kwargs):
            if '-MNf' in command:
                raise subprocess.CalledProcessError(255, command)
            return SimpleNamespace(returncode=255)
        with patch('navgpt.robot.ssh.subprocess.run', side_effect=fail_master):
            with self.assertRaisesRegex(RuntimeError, '192.168.123.18.*route'):
                SSHSDK(cfg, Sensors(cfg), read_only=True)

    def test_feedback_entrypoint_reports_connection_failure_without_traceback(self):
        from navgpt.robot.__main__ import main
        error = io.StringIO()
        path = str(Path(__file__).resolve().parents[1] / 'configs/experiments/go2.yaml')
        with patch.object(sys, 'argv', ['robot', '--config', path, '--feedback-only']), \
                patch('navgpt.robot.__main__.signal.signal'), \
                patch('navgpt.robot.ssh.SSHSDK', side_effect=RuntimeError('SSH connection failed')), \
                contextlib.redirect_stderr(error):
            with self.assertRaises(SystemExit) as result:
                main()
        self.assertEqual(result.exception.code, 1)
        self.assertIn('initialization failed', error.getvalue())
        self.assertNotIn('Traceback', error.getvalue())

    def test_clock_calibration_jitter_preserves_monotonic_offset(self):
        sdk, _ = self.sdk()
        sdk.offset = sdk.clock_error = None
        sdk.clock_session.request.side_effect = [
            (100., dict(remote_monotonic_s=200., local_received=100.1)),
            (100.98, dict(remote_monotonic_s=201., local_received=101.01)),
        ]
        sdk._sync_clock()
        previous = sdk.offset
        sdk._sync_clock()
        self.assertGreaterEqual(sdk.offset, previous)
        self.assertAlmostEqual(sdk.clock_error, .01)

    def test_clock_rate_drift_between_calibrations_is_bounded(self):
        sdk, _ = self.sdk()
        sdk.offset = sdk.clock_error = None
        sdk.options['clock_drift_ppm'] = 1000.
        sdk.clock_session.request.side_effect = [
            (100., dict(remote_monotonic_s=200., local_received=100.001)),
            (105., dict(remote_monotonic_s=205.002, local_received=105.001)),
        ]
        sdk._sync_clock()
        sdk._sync_clock()
        self.assertAlmostEqual(sdk.offset, -100.002)
        offset, error = sdk._clock_bounds(106.)
        self.assertLess(offset, sdk.offset)
        self.assertGreater(error, sdk.clock_error)

    def test_clock_ping_uses_separate_timeout(self):
        sdk, _ = self.sdk()
        sdk.offset = sdk.clock_error = None
        sdk.options['clock_timeout_s'] = 3.
        sdk.clock_session.request.return_value = (
            100., dict(remote_monotonic_s=200., local_received=100.1))
        sdk._sync_clock()
        sdk.clock_session.request.assert_called_once_with('ping', 3.)
        sdk.session.request.assert_not_called()

    def test_clock_ping_failure_reports_rtt_and_freshness_limit(self):
        sdk, _ = self.sdk()
        sdk.cfg['max_age_s'] = 3.
        sdk.clock_session.request.return_value = (
            100., dict(remote_monotonic_s=200., local_received=103.5))
        with self.assertRaisesRegex(RuntimeError, r'ping round trip 3\.500s, limit 3s'):
            sdk._sync_clock()

    def test_motion_adapter_opens_and_closes_independent_clock_session(self):
        cfg = config()
        cfg.update(ssh=dict(host='unitree@robot', python=sys.executable, sdk_setup=['/fake/setup']))
        control, clock = Mock(), Mock()
        clock.request.return_value = (100., dict(remote_monotonic_s=200., local_received=100.1))
        with patch('navgpt.robot.ssh.Session', side_effect=[control, clock]) as sessions, \
                patch('navgpt.robot.ssh.subprocess.run'), patch('navgpt.robot.ssh.subprocess.Popen'), \
                patch('navgpt.robot.ssh.threading.Thread'):
            sdk = SSHSDK(cfg, Sensors(cfg))
            sdk.close()
        control_command, clock_command = [call.args[1] for call in sessions.call_args_list]
        self.assertIn('/fake/setup', control_command)
        self.assertIn('"read_only": true', clock_command)
        self.assertNotIn('/fake/setup', clock_command)
        self.assertEqual(clock.request.call_count, 3)
        control.request.assert_not_called()
        control.close.assert_called_once()
        clock.close.assert_called_once()

    def test_camera_uses_a_separate_authenticated_master_until_sdk_close(self):
        cfg = config()
        cfg.update(ssh=dict(host='unitree@robot', python=sys.executable))
        control, clock = Mock(), Mock()
        clock.request.return_value = (100., dict(remote_monotonic_s=200., local_received=100.1))
        with patch('navgpt.robot.ssh.Session', side_effect=[control, clock]) as sessions, \
                patch('navgpt.robot.ssh.authenticate') as auth, \
                patch('navgpt.robot.ssh.subprocess.run') as run, \
                patch('navgpt.robot.ssh.subprocess.Popen'), patch('navgpt.robot.ssh.threading.Thread'):
            sdk = SSHSDK(cfg, Sensors(cfg))
            try:
                control_path = sdk.options['control_path']
                self.assertEqual(auth.call_count, 1)
                camera = sdk.camera_ssh_options()
                self.assertNotEqual(camera['control_path'], control_path)
                self.assertEqual(camera['host'], sdk.options['host'])
                self.assertEqual(sdk.camera_ssh_options(), camera)
                self.assertEqual([call.args[1][-1] for call in auth.call_args_list],
                                 [control_path, camera['control_path']])
                self.assertTrue(all(call.args[0]['control_path'] == control_path for call in sessions.call_args_list))
            finally:
                sdk.close()
            self.assertEqual([call.args[0][2] for call in run.call_args_list],
                             [camera['control_path'], control_path])

    def test_diagnostic_capture_opens_and_closes_a_separate_ssh_session(self):
        cfg = config()
        cfg.update(ssh=dict(host='unitree@robot', python=sys.executable, sdk_setup=['/fake/setup']),
                   turn_diagnostics=True)
        control, clock, capture = Mock(), Mock(), Mock()
        clock.request.return_value = (100., dict(remote_monotonic_s=200., local_received=100.1))
        with patch('navgpt.robot.ssh.Session', side_effect=[control, clock, capture]) as sessions, \
                patch('navgpt.robot.ssh.subprocess.run'), patch('navgpt.robot.ssh.subprocess.Popen'), \
                patch('navgpt.robot.ssh.threading.Thread'):
            sdk = SSHSDK(cfg, Sensors(cfg))
            sdk.close()
        _, command, callback = sessions.call_args.args
        self.assertIn('/fake/setup', command)
        self.assertIn('rt/api/sport/request', command)
        self.assertIn('rt/api/obstacles_avoid/request', command)
        self.assertEqual(callback, sdk._capture_event)
        capture.request.assert_not_called()
        capture.close.assert_called_once()

    def test_real_transient_read_only_clock_process_and_shutdown(self):
        options = dict(read_only=True)
        source = Path(ssh_remote.__file__).read_text()
        command = [sys.executable, '-u', '-c', source, json.dumps(options)]
        with patch('navgpt.robot.ssh.ssh_command', return_value=command):
            session = Session({}, '', lambda event: self.fail(str(event)))
        try:
            session.wait_ready(3)
            sent, reply = session.request('ping', 2)
            self.assertEqual(reply['code'], 0)
            self.assertLessEqual(sent, reply['remote_monotonic_s'])
            self.assertLessEqual(reply['remote_monotonic_s'], reply['local_received'])
        finally:
            session.close()
        self.assertFalse(session.thread.is_alive())
        self.assertEqual(session.process.returncode, 0)

    def test_startup_failure_reaches_local_session(self):
        source = Path(ssh_remote.__file__).read_text()
        blocked_sdk = 'import sys; sys.modules["unitree_sdk2py"] = None\n'
        command = [sys.executable, '-u', '-c', blocked_sdk + source, json.dumps(dict(read_only=False))]
        with patch('navgpt.robot.ssh.ssh_command', return_value=command):
            session = Session({}, '', lambda event: self.fail(str(event)))
        try:
            with self.assertRaisesRegex(RuntimeError, 'Onboard ObstaclesAvoidClient.*unitree_sdk2py'):
                session.wait_ready(3)
        finally:
            session.close()
        self.assertEqual(session.process.returncode, 1)

    def test_feedback_only_adapter_lifecycle_with_local_pipe_processes(self):
        cfg = config()
        cfg.update(transport='ssh', ssh=dict(host='unitree@robot', python=sys.executable))
        sensors = Sensors(cfg)
        producer = '''import json, select, sys, time
sequence = 0
while not select.select([sys.stdin], [], [], 0.02)[0]:
    now = time.monotonic()
    sequence += 1
    print(json.dumps(dict(protocol=1, sequence=sequence, pc_receive_monotonic_s=now,
        source_stamp_sec=int(now), source_stamp_nanosec=int((now-int(now))*1e9),
        position_m=[1., 2., 0.], rpy_rad=[0., 0., 0.],
        velocity_raw_mps=[0., 0., 0.], yaw_speed_radps=0., error_code=0)), flush=True)
'''
        def command(options, remote):
            if '--watch-stdin' in remote:
                return [sys.executable, '-u', '-c', producer]
            return ['sh', '-c', remote]
        with patch('navgpt.robot.ssh.ssh_command', side_effect=command), \
                patch('navgpt.robot.ssh.subprocess.run'):
            sdk = SSHSDK(cfg, sensors, read_only=True)
            try:
                deadline = time.monotonic() + 2
                while sensors.pose is None and time.monotonic() < deadline:
                    time.sleep(.01)
                self.assertIsNone(sdk.fault)
                self.assertIsNotNone(sensors.pose)
                self.assertEqual(sensors.pose.x, 0.)
                self.assertFalse(sdk.remote_ready())
                with self.assertRaisesRegex(RuntimeError, 'read-only'):
                    sdk.move(.1, 0.)
            finally:
                sdk.close()
            self.assertFalse(sdk.pose_thread.is_alive())
            self.assertFalse(sdk.sync_thread.is_alive())


class AvoidanceQueryRetryTests(unittest.TestCase):
    def motion(self, results):
        motion = AvoidanceMotion.__new__(AvoidanceMotion)
        motion.client = Mock()
        motion.client.SwitchGet.side_effect = results
        return motion

    def test_timeout_recovers_on_last_attempt(self):
        motion = self.motion([(3104, None), (3104, None), (0, True)])
        self.assertTrue(motion.enabled())
        self.assertEqual(motion.client.SwitchGet.call_count, 3)
        self.assertEqual(motion.client.method_calls, [unittest.mock.call.SwitchGet()] * 3)

    def test_persistent_timeout_is_bounded(self):
        motion = self.motion([(3104, None)] * 4)
        with self.assertRaises(MoveError) as caught:
            motion.enabled()
        self.assertEqual(caught.exception.code, 3104)
        self.assertEqual(motion.client.SwitchGet.call_count, 3)

    def test_other_errors_and_invalid_responses_are_not_retried(self):
        for result in [(3102, None), (0, None), (0, 1)]:
            with self.subTest(result=result):
                motion = self.motion([result])
                with self.assertRaises(MoveError):
                    motion.enabled()
                self.assertEqual(motion.client.SwitchGet.call_count, 1)

    def test_confirmed_disabled_state_is_returned(self):
        motion = self.motion([(3104, None), (0, False)])
        self.assertFalse(motion.enabled())
        self.assertEqual(motion.client.SwitchGet.call_count, 2)


class RemoteAvoidanceTests(unittest.TestCase):
    def execute(self, operations, expire_after_move=False, takeover_after_move=False,
                check_only=False, first_stop_code=0, require_remote=False, remote_sample=True,
                switch_code=0, acquire_code=0, takeover_during_acquire=False,
                disabled_get_code=0, enabled_get_code=0, switch_takes_effect=True,
                switch_get_results=None):
        calls = []
        callback = None
        query_results = iter(switch_get_results) if switch_get_results is not None else None

        class Client:
            enabled = False

            def SetTimeout(self, timeout):
                pass

            def Init(self):
                pass

            def SwitchGet(self):
                if query_results is not None:
                    return next(query_results)
                code = enabled_get_code if self.enabled else disabled_get_code
                if code:
                    return code, None
                return 0, self.enabled

            def SwitchSet(self, enabled):
                calls.append(('switch', enabled))
                if switch_code == 0 and switch_takes_effect:
                    self.enabled = enabled
                return switch_code

            def UseRemoteCommandFromApi(self, enabled):
                first_release = not enabled and ('api', False) not in calls
                calls.append(('api', enabled))
                if enabled and takeover_during_acquire:
                    callback(SimpleNamespace(lx=0., ly=0., rx=0., ry=0., keys=1))
                if enabled:
                    return acquire_code
                return first_stop_code if first_release else 0

            def Move(self, vx, vy, yaw):
                calls.append(('Move', vx, vy, yaw))
                if takeover_after_move and (vx or vy or yaw):
                    callback(SimpleNamespace(lx=0., ly=0., rx=0., ry=0., keys=1))
                return 0

        class Subscriber:
            def __init__(self, *args):
                pass

            def Init(self, handler, queue_size):
                nonlocal callback
                callback = handler
                if remote_sample:
                    callback(SimpleNamespace(lx=0., ly=0., rx=0., ry=0., keys=0))

            def Close(self):
                pass

        modules = {
            'unitree_sdk2py.core.channel': SimpleNamespace(
                ChannelFactoryInitialize=lambda *args: None, ChannelSubscriber=Subscriber),
            'unitree_sdk2py.go2.obstacles_avoid.obstacles_avoid_client': SimpleNamespace(ObstaclesAvoidClient=Client),
            'unitree_sdk2py.idl.unitree_go.msg.dds_': SimpleNamespace(WirelessController_=object),
        }
        options = dict(read_only=False, check_only=check_only, network_interface='br0',
                       require_remote_feedback=require_remote,
                       deadman_s=.01 if expire_after_move else .5, key_mask=65535, deadzone=.1,
                       remote_max_age_s=.5, remote_topic='rt/wirelesscontroller',
                       max_velocity_mps=.15, max_yaw_rps=.3, rpc_timeout_s=1.)
        chunks = [json.dumps(dict(id=index+1, **operation)).encode()+b'\n'
                  for index, operation in enumerate(operations)] + [b'']

        def read(*args):
            if expire_after_move and calls:
                time.sleep(.05)
            chunk = chunks.pop(0)
            operation = json.loads(chunk) if chunk else {}
            if operation.get('remote_neutral'):
                callback(SimpleNamespace(lx=0., ly=0., rx=0., ry=0., keys=0))
            if operation.get('remote_stale'):
                control = callback.__self__
                with control.wireless_lock:
                    control.remote_time -= 10
            return chunk

        output = io.StringIO()
        with patch.dict(sys.modules, modules), patch.object(sys, 'argv', ['remote', json.dumps(options)]), \
                patch.object(sys, 'stdin', SimpleNamespace(fileno=lambda: 0)), \
                patch.object(ssh_remote.select, 'select', return_value=([0], [], [])), \
                patch.object(ssh_remote.os, 'read', side_effect=read), contextlib.redirect_stdout(output):
            ssh_remote.main()
        return calls, [json.loads(line) for line in output.getvalue().splitlines()]

    def test_startup_sends_no_motion(self):
        calls, _ = self.execute([])
        self.assertEqual(calls, [('switch', True)])

    def test_startup_enables_before_querying_disabled_service(self):
        calls, messages = self.execute([], disabled_get_code=3104)
        self.assertEqual(calls, [('switch', True)])
        self.assertTrue(any(m['event'] == 'ready' for m in messages))

    def test_startup_requires_confirmed_avoidance(self):
        for options in (dict(enabled_get_code=3104), dict(switch_takes_effect=False)):
            with self.subTest(options=options):
                calls, messages = self.execute([], **options)
                self.assertEqual(calls, [('switch', True)])
                self.assertTrue(any(m['event'] == 'startup_error' for m in messages))
                self.assertFalse(any(m['event'] == 'ready' for m in messages))

    def test_diagnostic_does_not_enable_unresponsive_service(self):
        calls, messages = self.execute([], check_only=True, disabled_get_code=3104)
        self.assertEqual(calls, [])
        self.assertTrue(any(m['event'] == 'startup_error' for m in messages))

    def test_diagnostic_session_rejects_move_and_stop(self):
        calls, messages = self.execute([dict(op='move', vx=.1, yaw=0.), dict(op='stop')], check_only=True)
        self.assertEqual(calls, [])
        self.assertEqual([m['code'] for m in messages if m['event'] == 'reply'], [-1, -1])

    def test_avoidance_client_receives_velocity_and_stop(self):
        calls, replies = self.execute([dict(op='move', vx=.1, yaw=-.2), dict(op='stop')])
        self.assertEqual(calls, [('switch', True), ('api', True), ('Move', .1, 0., -.2),
                                 ('Move', 0., 0., 0.), ('api', False)])
        self.assertEqual([m['code'] for m in replies if m['event'] == 'reply'], [0, 0])
        move_reply = next(m for m in replies if m.get('id') == 1)
        self.assertGreaterEqual(move_reply['onboard_move_s'], 0.)

    def test_move_continues_after_switch_query_timeout_recovery(self):
        calls, messages = self.execute(
            [dict(op='move', vx=.1, yaw=0.), dict(op='stop')],
            switch_get_results=[(0, True), (3104, None), (3104, None), (0, True)])
        self.assertEqual([m['code'] for m in messages if m['event'] == 'reply'], [0, 0])
        self.assertIn(('Move', .1, 0., 0.), calls)

    def test_move_sends_no_velocity_when_switch_query_retries_fail(self):
        calls, messages = self.execute(
            [dict(op='move', vx=.1, yaw=0.)],
            switch_get_results=[(0, True)] + [(3104, None)] * 3)
        self.assertEqual([m['code'] for m in messages if m['event'] == 'reply'], [3104])
        self.assertEqual(calls, [('switch', True)])

    def test_optional_remote_allows_missing_feedback(self):
        calls, _ = self.execute([dict(op='move', vx=.1, yaw=0.)], remote_sample=False)
        self.assertEqual(calls, [('switch', True), ('api', True), ('Move', .1, 0., 0.),
                                 ('Move', 0., 0., 0.), ('api', False)])

    def test_remote_reverse_is_signed_and_refuses_turning(self):
        calls, messages = self.execute([dict(op='move', vx=-.1, yaw=0.), dict(op='move', vx=-.1, yaw=.1)])
        self.assertEqual(calls, [('switch', True), ('api', True), ('Move', -.1, 0., 0.),
                                 ('Move', 0., 0., 0.), ('api', False)])
        self.assertEqual([m['code'] for m in messages if m['event'] == 'reply'], [0, -1])

    def test_lateral_avoidance_command_is_sent_and_takeover_stops_it(self):
        command = dict(op='move', vx=0., yaw=0., vy=-.12)
        calls, messages = self.execute([command, command], takeover_after_move=True)
        self.assertEqual(calls, [('switch', True), ('api', True), ('Move', 0., -.12, 0.),
                                 ('Move', 0., 0., 0.), ('api', False)])
        self.assertEqual([m['code'] for m in messages if m['event'] == 'reply'], [0, -1])

    def test_required_remote_rejects_missing_feedback(self):
        calls, messages = self.execute([dict(op='move', vx=.1, yaw=0.)],
                                      require_remote=True, remote_sample=False)
        self.assertEqual(calls, [('switch', True)])
        self.assertTrue(any(m.get('code') == -1 for m in messages))

    def test_failed_stop_retries_during_cleanup(self):
        calls, messages = self.execute([dict(op='move', vx=.1, yaw=0.), dict(op='stop')], first_stop_code=7)
        self.assertEqual(calls, [('switch', True), ('api', True), ('Move', .1, 0., 0.),
                                 ('Move', 0., 0., 0.), ('api', False), ('Move', 0., 0., 0.), ('api', False)])
        self.assertIn(7, [m['code'] for m in messages if m['event'] == 'reply'])

    def test_remote_deadman_stops_without_new_commands(self):
        calls, messages = self.execute([dict(op='move', vx=.1, yaw=0.)], expire_after_move=True)
        self.assertEqual(calls, [('switch', True), ('api', True), ('Move', .1, 0., 0.),
                                 ('Move', 0., 0., 0.), ('api', False)])
        self.assertTrue(any(m['event'] == 'fault' for m in messages))

    def test_manual_takeover_stops_with_optional_remote(self):
        calls, messages = self.execute([dict(op='move', vx=.1, yaw=0.)], takeover_after_move=True)
        self.assertEqual(calls, [('switch', True), ('api', True), ('Move', .1, 0., 0.),
                                 ('Move', 0., 0., 0.), ('api', False)])
        self.assertTrue(any(m.get('takeover') for m in messages))

    def test_handback_requires_neutral_input_and_reuses_ssh_session(self):
        operations = [dict(op='move', vx=.1, yaw=0.), dict(op='stop'), dict(op='rearm'),
                      dict(op='rearm', remote_neutral=True), dict(op='move', vx=.1, yaw=0.)]
        calls, messages = self.execute(operations, takeover_after_move=True)
        self.assertEqual([m['code'] for m in messages if m['event'] == 'reply'], [0, 0, -1, 0, 0])
        self.assertEqual(sum(m['event'] == 'rearmed' for m in messages), 1)
        self.assertEqual(calls.count(('Move', .1, 0., 0.)), 2)

    def test_handback_after_optional_remote_goes_silent_at_neutral(self):
        operations = [dict(op='move', vx=.1, yaw=0.), dict(op='stop'),
                      dict(op='rearm', remote_stale=True),
                      dict(op='rearm', remote_neutral=True, remote_stale=True)]
        for required in (False, True):
            with self.subTest(require_remote=required):
                _, messages = self.execute(operations, takeover_after_move=True, require_remote=required)
                replies = {m['id']: m for m in messages if m['event'] == 'reply'}
                self.assertIn('last wireless input was active', replies[3]['error'])
                self.assertEqual(replies[4]['code'], -1 if required else 0)
                if required:
                    self.assertIn('required wireless feedback is stale', replies[4]['error'])

    def test_switch_failure_rejects_velocity(self):
        calls, messages = self.execute([dict(op='move', vx=.1, yaw=0.)], switch_code=7)
        self.assertEqual(calls, [('switch', True)])
        self.assertTrue(any(m['event'] == 'startup_error' and 'SwitchSet(True) failed: 7' in m['reason']
                            for m in messages))
        self.assertFalse(any(m['event'] == 'ready' for m in messages))

    def test_failed_acquisition_still_releases_api_control(self):
        calls, messages = self.execute([dict(op='move', vx=.1, yaw=0.)], acquire_code=8)
        self.assertEqual(calls, [('switch', True), ('api', True), ('Move', 0., 0., 0.), ('api', False)])
        self.assertIn(8, [m['code'] for m in messages if m['event'] == 'reply'])

    def test_takeover_during_acquisition_prevents_nonzero_velocity(self):
        calls, messages = self.execute([dict(op='move', vx=.1, yaw=0.)], takeover_during_acquire=True)
        self.assertEqual(calls, [('switch', True), ('api', True), ('Move', 0., 0., 0.), ('api', False)])
        self.assertTrue(any(m.get('takeover') for m in messages))


if __name__ == '__main__':
    unittest.main()


class SSHPasswordTests(unittest.TestCase):
    def test_password_auth_uses_private_temporary_files_and_cleans_up(self):
        from navgpt.robot.ssh import authenticate
        password = 'test-password-only'
        captured = []
        def run(arguments, **kwargs):
            helper = Path(kwargs['env']['SSH_ASKPASS'])
            secret = helper.parent / 'password'
            self.assertEqual(secret.stat().st_mode & 0o777, 0o600)
            self.assertEqual(helper.stat().st_mode & 0o777, 0o700)
            self.assertEqual(secret.read_text(), password + '\n')
            self.assertNotIn(password, ' '.join(arguments))
            self.assertEqual(kwargs['env']['SSH_ASKPASS_REQUIRE'], 'force')
            captured.append(helper.parent)
        with patch('navgpt.robot.ssh.subprocess.run', side_effect=run):
            authenticate({'host': 'unitree@test', 'password': password}, ['ssh', '-MNf'])
        self.assertFalse(captured[0].exists())
