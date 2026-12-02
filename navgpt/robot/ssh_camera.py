"""Lossless onboard RGB-D stream using the SSH adapter's calibrated clock."""
import json
import logging
import shlex
import struct
import subprocess
import threading
import time
import zlib

import numpy as np

from .sensors import RGBD
from .ssh import remote_path, ssh_command


logger = logging.getLogger(__name__)


def read_exact(stream, size):
    data = bytearray()
    while len(data) < size:
        chunk = stream.read(size-len(data))
        if not chunk:
            raise RuntimeError('SSH RGB-D stream closed')
        data.extend(chunk)
    return bytes(data)


class SSHCamera:
    def __init__(self, sensors, config, sdk):
        self.sensors, self.config, self.sdk = sensors, config, sdk
        self.stream_fps = config.get('stream_fps')
        self.process = self.thread = None
        self.quit = threading.Event()
        self.sequence = 0
        self.previous_stamp = None
        self.previous_source_stamp = None
        self.previous_remote_stamp = None
        self.domain = None
        self.rejecting_frames = False

    def start(self):
        camera = self.config
        transform = np.asarray(camera['camera_to_body'], dtype=float)
        if (transform.shape != (4, 4) or not np.isfinite(transform).all()
                or not np.allclose(transform[3], [0, 0, 0, 1])
                or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-4)
                or not np.isclose(np.linalg.det(transform[:3, :3]), 1, atol=1e-4)):
            raise ValueError('camera_to_body must be a rigid optical-to-body 4x4 transform')
        command = 'exec ' + remote_path(camera.get('command', '~/.cache/navgpt-go2-camera/build/go2_camera'))
        arguments = [camera.get('serial') or '-', camera['width'], camera['height'], camera['fps']]
        if self.stream_fps is not None:
            arguments.append(self.stream_fps)
        command += ' ' + ' '.join(shlex.quote(str(value)) for value in arguments)
        self.process = subprocess.Popen(ssh_command(self.sdk.camera_ssh_options(), command),
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.thread = threading.Thread(target=self._capture, daemon=True)
        self.thread.start()

    def _capture(self):
        try:
            while not self.quit.is_set():
                if self.stream_fps is not None:
                    self.process.stdin.write(b'F')
                    self.process.stdin.flush()
                self.receive(self.process.stdout)
        except Exception as error:
            if not self.quit.is_set():
                self.sensors.error = 'SSH RGB-D capture failed: ' + str(error)

    def receive(self, stream):
        metadata_size, payload_size = struct.unpack('!II', read_exact(stream, 8))
        width, height = self.config['width'], self.config['height']
        expected = width*height*5
        if not 0 < metadata_size <= 8192 or not 0 < payload_size <= expected+65536:
            raise ValueError('invalid RGB-D packet size')
        metadata = json.loads(read_exact(stream, metadata_size))
        payload = read_exact(stream, payload_size)
        received = time.monotonic()
        if (metadata['protocol'] != 1 or type(metadata['sequence']) is not int
                or metadata['sequence'] <= self.sequence
                or (metadata['width'], metadata['height']) != (width, height)):
            raise ValueError('invalid RGB-D dimensions or sequence')
        decoder = zlib.decompressobj()
        pixels = decoder.decompress(payload, expected+1)
        if len(pixels) != expected or not decoder.eof or decoder.unused_data:
            raise ValueError('invalid RGB-D pixel payload')
        offset, uncertainty = self.sdk._clock_bounds(received)
        if offset is None:
            raise RuntimeError('SSH camera clock is not calibrated')
        bound = self.sensors.cfg['camera_time_latency_bound_s']
        sampled = metadata['sampled_remote'] + offset - bound
        depth_sampled = metadata['depth_remote'] + offset - bound
        scale = metadata['scale']
        intrinsics = metadata['intrinsics']
        values = [metadata['sampled_ms'], sampled, depth_sampled, scale, *[intrinsics[k] for k in ('fx', 'fy', 'cx', 'cy')],
                  *intrinsics['coefficients']]
        if not all(np.isfinite(value) for value in values) or scale <= 0 or min(intrinsics['fx'], intrinsics['fy']) <= 0:
            raise ValueError('invalid RGB-D calibration or timestamp')
        source_stamp = metadata['sampled_ms']
        domain = metadata['time_domain']
        if (self.previous_source_stamp is not None and
                (source_stamp <= self.previous_source_stamp or self.domain != domain)):
            raise RuntimeError(
                'SSH camera source clock changed: '
                f'raw_ms={self.previous_source_stamp}->{source_stamp}, '
                f'domain={self.domain}->{domain}')
        self.sequence = metadata['sequence']
        self.previous_source_stamp, self.domain = source_stamp, domain
        color_age = received - sampled
        depth_age = received - depth_sampled
        skew = abs(sampled - depth_sampled)
        max_age = self.sensors.cfg['max_age_s']
        max_skew = self.sensors.cfg['rgbd_max_skew_s']
        if not (0 <= color_age <= max_age and 0 <= depth_age <= max_age and skew <= max_skew):
            reason = (f'discarded SSH RGB-D frame {self.sequence}: color age {color_age:.3f}s, '
                      f'depth age {depth_age:.3f}s, skew {skew:.6f}s '
                      f'(limits {max_age:.3f}s age, {max_skew:.6f}s skew)')
            self.sensors.rgbd_rejection = reason
            if not self.rejecting_frames:
                logger.warning('%s', reason)
                self.rejecting_frames = True
            return
        # Clock-bound updates can overlap previously published samples.
        # Keep the last frame until both mapped clock domains advance again.
        if (self.previous_stamp is not None and
                (sampled <= self.previous_stamp
                 or metadata['sampled_remote'] <= self.previous_remote_stamp)):
            return
        rgb_size = width*height*3
        rgb = np.frombuffer(pixels[:rgb_size], dtype=np.uint8).reshape(height, width, 3).copy()
        depth = np.frombuffer(pixels[rgb_size:], dtype='<u2').reshape(height, width).astype(float)*scale
        # librealsense uses capitalized names in its C++ string representation.
        intrinsics['distortion_model'] = intrinsics['distortion_model'].lower().replace(' ', '_')
        frame = RGBD(rgb, depth, intrinsics, np.asarray(self.config['camera_to_body'], dtype=float),
                     metadata['sampled_ms'], metadata['time_domain'], received,
                     sampled, bound+uncertainty, depth_sampled,
                     getattr(self.sdk, 'pairing_clock', None), metadata['sampled_remote']-bound, bound)
        self.previous_stamp = sampled
        self.previous_remote_stamp = metadata['sampled_remote']
        self.rejecting_frames = False
        with self.sensors.lock:
            self.sensors.frame = frame
            self.sensors.rgbd_rejection = None

    def close(self):
        self.quit.set()
        if self.process:
            self.process.stdin.close()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            self.process.stdout.close()
        if self.thread:
            self.thread.join(timeout=2)
