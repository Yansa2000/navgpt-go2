"""D455 frames and continuous local odometry, with bounded source-clock age."""
from dataclasses import dataclass
from collections import deque
import math
import threading
import time
import uuid

import numpy as np


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    yaw: float
    received: float  # Sample time mapped to this host's monotonic clock.
    frame_id: str
    source: str = 'external'
    received_monotonic: float | None = None
    clock_error_s: float = 0.0
    # Independent source error in a shared clock, used only for relative pairing.
    pairing_clock: str | None = None
    pairing_stamp: float | None = None
    pairing_error_s: float = 0.0


@dataclass(frozen=True)
class RGBD:
    rgb: np.ndarray
    depth: np.ndarray
    intrinsics: dict
    camera_to_body: np.ndarray
    sampled_ms: float
    time_domain: str
    received: float
    sampled_monotonic: float | None = None
    clock_error_s: float = 0.0
    depth_sampled_monotonic: float | None = None
    pairing_clock: str | None = None
    pairing_stamp: float | None = None
    pairing_error_s: float = 0.0


class RGBDNotReady(RuntimeError):
    """No frame currently meets the freshness checks."""


class OdometryNotReady(RuntimeError):
    """No pose currently meets the freshness checks."""


class ClockMapper:
    """Conservative device-to-host mapping under a configured delivery bound.

    This is a bounded-delay assumption, not hardware/PTP clock synchronization.
    Subtracting the bound from the earliest observed offset ages conservatively.
    """
    def __init__(self, latency_bound_s, jump_s):
        self.bound, self.jump = latency_bound_s, jump_s
        self.last = self.offset = self.domain = None

    def map(self, sampled, received, domain):
        if not all(math.isfinite(v) for v in (sampled, received)) or sampled < 0:
            raise ValueError('invalid source timestamp')
        if self.last is not None:
            previous, arrival = self.last
            if domain != self.domain or sampled < previous:
                raise RuntimeError('source clock reset or time domain changed')
            if sampled == previous:
                return None
            if abs((sampled-previous)-(received-arrival)) > self.jump:
                raise RuntimeError('source clock jump or excessive delivery delay')
        candidate = received-sampled
        self.offset = candidate if self.offset is None else min(self.offset, candidate)
        self.last, self.domain = (sampled, received), domain
        return sampled+self.offset-self.bound


class SDKOdometry:
    """SDK estimated position and IMU yaw in a startup-local frame, never a map."""
    def __init__(self, sensors, config):
        self.sensors, self.cfg = sensors, config
        self.origin = self.previous = None
        self.frame_id = 'go2-odom-' + uuid.uuid4().hex

    def update(self, state):
        x, y = state['position'][:2]
        yaw, stamp = state['rpy'][2], state['sampled_monotonic']
        if not all(math.isfinite(v) for v in (x, y, yaw, stamp)):
            raise RuntimeError('SDK odometry contains nonfinite feedback')
        if self.previous is not None:
            px, py, heading, previous_stamp = self.previous
            dt = stamp-previous_stamp
            distance = math.hypot(x-px, y-py)
            turn = abs(math.atan2(math.sin(yaw-heading), math.cos(yaw-heading)))
            if (dt <= 0 or distance > self.cfg['odometry_jump_margin_m'] + self.cfg['odometry_max_speed_mps']*dt
                    or turn > self.cfg['odometry_jump_margin_rad'] + self.cfg['odometry_max_yaw_rps']*dt):
                raise RuntimeError('SDK odometry discontinuity; check reference and restart service')
        self.previous = x, y, yaw, stamp
        self.origin = self.origin or (x, y, yaw)
        ox, oy, heading = self.origin
        dx, dy = x-ox, y-oy
        self.sensors.update_odometry(dx*math.cos(heading)+dy*math.sin(heading),
                                     -dx*math.sin(heading)+dy*math.cos(heading),
                                     math.atan2(math.sin(yaw-heading), math.cos(yaw-heading)),
                                     self.frame_id, stamp, source='sdk',
                                     received_monotonic=state['received'], clock_error_s=state['clock_error_s'],
                                     pairing_clock=state.get('pairing_clock'),
                                     pairing_stamp=state.get('pairing_stamp'),
                                     pairing_error_s=state.get('pairing_error_s', 0.0))


class Sensors:
    def __init__(self, config=None):
        self.cfg = config or {}
        self.history = deque(maxlen=4096)
        self.reference = self.last_pose_stamp = None
        self.lock = threading.Lock()
        self.frame = self.pose = None
        self.error = None
        self.rgbd_rejection = None
        self.odometry_listener = None
        self.invalid_listener = None

    def snapshot(self):
        with self.lock:
            return self.frame, self.pose

    def invalidate_pose(self):
        with self.lock:
            self.pose = None
            self.history.clear()
            if self.invalid_listener:
                self.invalid_listener('odometry invalidated')

    def update_odometry(self, x, y, yaw, frame_id, sampled_monotonic, valid=True,
                        source='external', received_monotonic=None, clock_error_s=0.0,
                        pairing_clock=None, pairing_stamp=None, pairing_error_s=0.0):
        if source != self.cfg.get('odometry_source', source):
            raise ValueError('odometry source does not match configured source')
        now = time.monotonic()
        values = x, y, yaw, sampled_monotonic, clock_error_s
        if (not isinstance(frame_id, str) or not frame_id.strip()
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values)
                or sampled_monotonic > now or clock_error_s < 0):
            raise ValueError('invalid odometry')
        if pairing_clock is not None:
            if (not isinstance(pairing_clock, str) or not pairing_clock
                    or any(isinstance(value, bool) or not isinstance(value, (int, float))
                           or not math.isfinite(value) for value in (pairing_stamp, pairing_error_s))
                    or pairing_stamp < 0 or pairing_error_s < 0):
                raise ValueError('invalid odometry pairing clock')
        if valid is not True:
            self.invalidate_pose()
            return
        pose = Pose(x, y, yaw, sampled_monotonic, frame_id, source,
                    now if received_monotonic is None else received_monotonic, clock_error_s,
                    pairing_clock, pairing_stamp, pairing_error_s)
        with self.lock:
            if self.reference is not None and self.reference != frame_id:
                self.error = 'odometry frame changed; restart service after checking reference'
            if self.last_pose_stamp is not None and sampled_monotonic <= self.last_pose_stamp:
                raise ValueError('out-of-order odometry sample')
            if self.cfg and self.pose and self.pose.frame_id == frame_id:
                dt = sampled_monotonic-self.pose.received
                distance = math.hypot(x-self.pose.x, y-self.pose.y)
                turn = abs(math.atan2(math.sin(yaw-self.pose.yaw), math.cos(yaw-self.pose.yaw)))
                if (distance > self.cfg['odometry_jump_margin_m'] + self.cfg['odometry_max_speed_mps']*dt or
                        turn > self.cfg['odometry_jump_margin_rad'] + self.cfg['odometry_max_yaw_rps']*dt):
                    self.error = 'odometry discontinuity; check reference and restart service'
                    raise RuntimeError(self.error)
            self.reference, self.last_pose_stamp = frame_id, sampled_monotonic
            self.pose = pose
            self.history.append(pose)
            if self.odometry_listener:
                self.odometry_listener(pose)

    def pair(self, frame):
        stamp = frame.sampled_monotonic
        if stamp is None:
            return None
        with self.lock:
            history = list(self.history)
        if not history:
            return None
        # Samples from the same onboard clock share the SSH offset. Pair in that
        # clock so a common offset and its uncertainty cancel from the time difference.
        shared_clock = frame.pairing_clock is not None and frame.pairing_stamp is not None
        if shared_clock:
            history = [p for p in history if p.pairing_clock == frame.pairing_clock
                       and p.pairing_stamp is not None]
            if not history:
                return None
            stamp = frame.pairing_stamp
        sample_time = lambda pose: pose.pairing_stamp if shared_clock else pose.received
        frame_error = frame.pairing_error_s if shared_clock else frame.clock_error_s
        pose_error = lambda pose: pose.pairing_error_s if shared_clock else pose.clock_error_s
        limit = self.cfg.get('pose_pair_max_error_s', .1)
        before = next((p for p in reversed(history) if sample_time(p) <= stamp), None)
        after = next((p for p in history if sample_time(p) >= stamp), None)
        if before and after and before.frame_id == after.frame_id and sample_time(after) > sample_time(before):
            error = max(stamp-sample_time(before), sample_time(after)-stamp) + frame_error + max(pose_error(before), pose_error(after))
            if error > limit:
                return None
            ratio = (stamp-sample_time(before))/(sample_time(after)-sample_time(before))
            turn = math.atan2(math.sin(after.yaw-before.yaw), math.cos(after.yaw-before.yaw))
            yaw = before.yaw+ratio*turn
            pose = Pose(before.x+ratio*(after.x-before.x), before.y+ratio*(after.y-before.y),
                        math.atan2(math.sin(yaw), math.cos(yaw)), frame.sampled_monotonic, before.frame_id,
                        before.source, frame.received, error, frame.pairing_clock,
                        frame.pairing_stamp, error if shared_clock else 0.0)
            return pose, 'interpolated', error
        nearest = min(history, key=lambda p: abs(sample_time(p)-stamp))
        error = abs(sample_time(nearest)-stamp)+frame_error+pose_error(nearest)
        return (nearest, 'nearest', error) if error <= limit else None

    def fresh(self, max_age, require_pose=True, require_frame=True):
        frame, pose = self.snapshot()
        now = time.monotonic()
        if self.error:
            raise RuntimeError(self.error)
        if require_frame:
            if frame is None:
                raise RGBDNotReady('RGB-D awaiting first valid frame')
            sampled = frame.sampled_monotonic
            if sampled is None and self.cfg:
                raise RuntimeError('RGB-D source clock is not mapped')
            source_age = now - (sampled if sampled is not None else frame.received)
            received_age = now - frame.received
            if not 0 <= source_age <= max_age or not 0 <= received_age <= max_age:
                raise RGBDNotReady(
                    f'RGB-D frame stale or timestamp invalid (source age {source_age:.3f}s, '
                    f'receive age {received_age:.3f}s, limit {max_age:g}s)')
            if frame.depth_sampled_monotonic is not None:
                depth_age = now - frame.depth_sampled_monotonic
                if not 0 <= depth_age <= max_age:
                    raise RGBDNotReady(
                        f'depth source sample stale or timestamp invalid (age {depth_age:.3f}s, limit {max_age:g}s)')
        if require_pose and (pose is None or not 0 <= now-pose.received <= max_age):
            raise OdometryNotReady('continuous odometry unavailable or stale')
        return frame, pose


class D455:
    def __init__(self, sensors, config):
        self.sensors, self.config = sensors, config
        self.quit = threading.Event()
        self.pipeline = self.thread = None

    def start(self):
        import pyrealsense2 as rs
        transform = np.asarray(self.config['camera_to_body'], dtype=float)
        if (transform.shape != (4, 4) or not np.isfinite(transform).all()
                or not np.allclose(transform[3], [0, 0, 0, 1])
                or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-4)
                or not np.isclose(np.linalg.det(transform[:3, :3]), 1, atol=1e-4)):
            raise ValueError('camera_to_body must be a rigid optical-to-body 4x4 transform')
        pipeline, cfg = rs.pipeline(), rs.config()
        if self.config.get('serial'):
            cfg.enable_device(self.config['serial'])
        width, height, fps = (int(self.config[k]) for k in ('width', 'height', 'fps'))
        cfg.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
        cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        profile = pipeline.start(cfg)
        self.pipeline = pipeline
        scale = profile.get_device().first_depth_sensor().get_depth_scale()
        align = rs.align(rs.stream.color)
        mapper = ClockMapper(self.sensors.cfg.get('camera_time_latency_bound_s', .02),
                             self.sensors.cfg.get('clock_jump_s', .5))

        def capture():
            try:
                while not self.quit.is_set():
                    ready, raw = pipeline.try_wait_for_frames(timeout_ms=1000)
                    if not ready:
                        continue
                    received = time.monotonic()
                    frames = align.process(raw)
                    color, depth = frames.get_color_frame(), frames.get_depth_frame()
                    if not color or not depth:
                        continue
                    sampled_ms, depth_ms = float(color.get_timestamp()), float(depth.get_timestamp())
                    domain = str(color.get_frame_timestamp_domain())
                    if domain != str(depth.get_frame_timestamp_domain()) or abs(sampled_ms-depth_ms)/1000 > self.sensors.cfg.get('rgbd_max_skew_s', .03):
                        raise RuntimeError('RGB/depth timestamps or domains do not match')
                    sampled = mapper.map(sampled_ms/1000, received, domain)
                    if sampled is None:
                        continue
                    depth_sampled = sampled + (depth_ms-sampled_ms)/1000
                    if received-min(sampled, depth_sampled) > self.sensors.cfg.get('max_age_s', .3):
                        self.sensors.rgbd_rejection = 'discarded stale local RGB-D sample'
                        continue
                    intr = depth.profile.as_video_stream_profile().intrinsics
                    frame = RGBD(np.asanyarray(color.get_data()).copy(),
                                 np.asanyarray(depth.get_data()).astype(float)*scale,
                                 dict(fx=intr.fx, fy=intr.fy, cx=intr.ppx, cy=intr.ppy,
                                      distortion_model=str(intr.model), coefficients=list(intr.coeffs)),
                                 transform, sampled_ms, domain, received, sampled, mapper.bound, depth_sampled)
                    with self.sensors.lock:
                        self.sensors.frame = frame
                        self.sensors.rgbd_rejection = None
            except Exception as exc:
                if not self.quit.is_set():
                    self.sensors.error = 'D455 capture failed: '+str(exc)
        self.thread = threading.Thread(target=capture, daemon=True)
        self.thread.start()

    def close(self):
        self.quit.set()
        if self.thread:
            self.thread.join(timeout=2)
        if self.pipeline:
            self.pipeline.stop()

