"""Lossless RGB decoding, source age and truncated stream regressions."""
import io
import json
import struct
import time
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from navgpt.robot.config import validate_config
from navgpt.robot.sensors import Sensors, Pose
from navgpt.robot.ssh_camera import SSHCamera
from tests.test_go2_robot import config


class SSHCameraTests(unittest.TestCase):
    def setUp(self):
        self.sensors = Sensors(config())
        self.camera = SSHCamera(self.sensors, dict(width=2, height=1, camera_to_body=np.eye(4).tolist()),
                                SimpleNamespace(_clock_bounds=lambda received: (-100., .002)))

    def packet(self, age=.05, sequence=1, sampled_ms=1000., domain="0"):
        import zlib
        sampled = time.monotonic()+100-age
        metadata = dict(protocol=2, sequence=sequence, width=2, height=1, sampled_ms=sampled_ms,
                        sampled_remote=sampled,
                        time_domain=domain,
                        intrinsics=dict(fx=100., fy=100., cx=1., cy=0.,
                                        distortion_model='distortion.None', coefficients=[0.]*5))
        header = json.dumps(metadata).encode()
        pixels = bytes([1, 2, 3, 4, 5, 6])
        payload = zlib.compress(pixels)
        return struct.pack('!II', len(header), len(payload))+header+payload

    def test_clock_recalibration_overlap_is_skipped_and_recovers(self):
        with patch('time.monotonic', return_value=1000.):
            self.camera.receive(io.BytesIO(self.packet()))
        first = self.sensors.frame
        self.camera.sdk._clock_bounds = lambda received: (-100.1, .002)
        with patch('time.monotonic', return_value=1000.03):
            self.camera.receive(io.BytesIO(self.packet(sequence=2, sampled_ms=1033.)))
        self.assertIs(self.sensors.frame, first)
        with patch('time.monotonic', return_value=1000.2):
            self.camera.receive(io.BytesIO(self.packet(sequence=3, sampled_ms=1066.)))
        self.assertGreater(self.sensors.frame.sampled_monotonic, first.sampled_monotonic)
        self.assertEqual(self.camera.sequence, 3)

    def test_true_source_reset_or_domain_change_is_rejected(self):
        for timestamp, domain in ((999., "0"), (1033., "1")):
            with self.subTest(timestamp=timestamp, domain=domain):
                self.setUp()
                self.camera.receive(io.BytesIO(self.packet()))
                first = self.sensors.frame
                with self.assertRaisesRegex(RuntimeError, 'source clock'):
                    self.camera.receive(io.BytesIO(self.packet(
                        sequence=2, sampled_ms=timestamp, domain=domain)))
                self.assertIs(self.sensors.frame, first)

    def test_lossless_color_and_metric_depth(self):
        self.camera.receive(io.BytesIO(self.packet()))
        frame, _ = self.sensors.snapshot()
        np.testing.assert_array_equal(frame.rgb, [[[1, 2, 3], [4, 5, 6]]])
        self.assertFalse(hasattr(frame, 'depth'))
        self.assertAlmostEqual(frame.clock_error_s, self.sensors.cfg['camera_time_latency_bound_s']+.002)

    def test_bad_frame_is_dropped_and_the_capture_loop_recovers(self):
        for bad_frame in (dict(age=2.), dict(age=-.1)):
            with self.subTest(bad_frame=bad_frame), patch('time.monotonic', return_value=1000.):
                self.setUp()
                stream = io.BytesIO(self.packet(**bad_frame) + self.packet(sequence=2, sampled_ms=1033.))
                self.camera.process = SimpleNamespace(stdout=stream)
                receive = self.camera.receive

                def receive_and_check(stream):
                    receive(stream)
                    if self.camera.sequence == 1:
                        self.assertIsNone(self.sensors.frame)
                        self.assertIn('discarded SSH RGB frame 1', self.sensors.rgb_rejection)
                    else:
                        self.assertIsNone(self.sensors.rgb_rejection)
                        self.camera.quit.set()

                with patch.object(self.camera, 'receive', side_effect=receive_and_check):
                    with self.assertLogs('navgpt.robot.ssh_camera', level='WARNING'):
                        self.camera._capture()
                self.assertEqual(self.camera.sequence, 2)
                self.assertIsNone(self.sensors.error)
                self.assertEqual(self.sensors.fresh(.3, require_pose=False)[0].sampled_ms, 1033.)

    def test_truncated_packet_never_replaces_frame(self):
        with self.assertRaisesRegex(RuntimeError, 'closed'):
            self.camera.receive(io.BytesIO(self.packet()[:-1]))
        self.assertIsNone(self.sensors.frame)

    def test_old_rgbd_protocol_requires_onboard_program_upgrade(self):
        packet = self.packet()
        header_size, payload_size = struct.unpack('!II', packet[:8])
        header = json.loads(packet[8:8+header_size])
        header['protocol'] = 1
        header = json.dumps(header).encode()
        legacy = struct.pack('!II', len(header), payload_size) + header + packet[8+header_size:]
        with self.assertRaisesRegex(ValueError, 'protocol 2 required; rebuild'):
            self.camera.receive(io.BytesIO(legacy))
        self.assertIsNone(self.sensors.frame)

    def test_paced_camera_requests_one_packet_at_a_time_even_after_stale_frame(self):
        self.camera.stream_fps = 5
        self.camera.process = SimpleNamespace(
            stdin=io.BytesIO(),
            stdout=io.BytesIO(self.packet(age=2.) + self.packet(sequence=2, sampled_ms=1033.)),
        )
        receive = self.camera.receive

        def receive_one(stream):
            self.assertEqual(self.camera.process.stdin.getvalue(), b'F' * (self.camera.sequence + 1))
            receive(stream)
            if self.camera.sequence == 2:
                self.camera.quit.set()

        with patch.object(self.camera, 'receive', side_effect=receive_one):
            with self.assertLogs('navgpt.robot.ssh_camera', level='WARNING'):
                self.camera._capture()
        self.assertEqual(self.camera.process.stdin.getvalue(), b'FF')
        self.assertIsNone(self.sensors.error)
        self.assertEqual(self.sensors.frame.sampled_ms, 1033.)

    def test_stream_fps_requires_ssh_and_cannot_exceed_capture_fps(self):
        cfg = config()
        cfg.update(transport='ssh', ssh=dict(host='unitree@192.168.100.100'))
        camera = cfg['camera']
        camera.update(transport='ssh', stream_fps=5)
        validate_config(cfg)
        for invalid in (0, True, 3.5, camera['fps'] + 1):
            with self.subTest(invalid=invalid):
                camera['stream_fps'] = invalid
                with self.assertRaisesRegex(ValueError, 'robot.camera.stream_fps'):
                    validate_config(cfg)
        camera.update(transport='local', stream_fps=5)
        with self.assertRaisesRegex(ValueError, 'robot.camera.stream_fps'):
            validate_config(cfg)

    def test_replayed_sequence_is_rejected(self):
        self.camera.receive(io.BytesIO(self.packet()))
        with self.assertRaisesRegex(ValueError, 'sequence'):
            self.camera.receive(io.BytesIO(self.packet()))

    def test_shared_onboard_clock_cancels_ssh_offset_uncertainty(self):
        self.camera.receive(io.BytesIO(self.packet()))
        frame = replace(self.sensors.frame, pairing_clock='session-a',
                        pairing_stamp=100., pairing_error_s=.02, clock_error_s=.15)
        now = time.monotonic()
        self.sensors.history.extend([
            Pose(0., 0., 0., now-.2, 'odom', clock_error_s=.15,
                 pairing_clock='session-a', pairing_stamp=99.99, pairing_error_s=.02),
            Pose(.1, 0., 0., now-.1, 'odom', clock_error_s=.15,
                 pairing_clock='session-a', pairing_stamp=100.01, pairing_error_s=.02),
        ])
        paired, method, error = self.sensors.pair(frame)
        self.assertEqual(method, 'interpolated')
        self.assertAlmostEqual(paired.x, .05)
        self.assertAlmostEqual(error, .05)
        self.assertEqual(paired.received, frame.sampled_monotonic)
        self.assertIsNone(self.sensors.pair(replace(frame, pairing_clock='session-b')))
        self.assertIsNone(self.sensors.pair(replace(frame, pairing_error_s=.2)))
