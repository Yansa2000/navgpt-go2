"""Go2 configuration validation without hardware imports."""
import math
import hashlib
import json


def config_digest(config):
    hardware = {key: value for key, value in config.items() if key not in ("url", "instruction")}
    if isinstance(hardware.get('ssh'), dict):
        hardware['ssh'] = {key: value for key, value in hardware['ssh'].items() if key != 'password'}
    return hashlib.sha256(json.dumps(hardware, sort_keys=True).encode()).hexdigest()


def sdk_status_ready(state, config):
    """Interpret the raw sport status using this robot's firmware configuration."""
    code = state.get('error_code') if state else None
    return type(code) is int and code in config.get('sdk_ready_status_codes', [0])

# Motion limits and calibration deliberately have no hardware defaults.
POSITIVE = ('place_snap_radius_m', 'sdk_time_latency_bound_s', 'camera_time_latency_bound_s',
            'clock_jump_s', 'pose_pair_max_error_s',
            'vla_request_timeout_s', 'rpc_timeout_s', 'period_s', 'action_timeout_s',
            'max_age_s', 'retrace_segment_max_m', 'position_tolerance_m', 'yaw_tolerance_rad',
            'min_turn_deg', 'min_forward_m', 'min_lateral_m',
            'position_gain', 'turn_yaw_gain', 'stop_timeout_s', 'stop_velocity_mps',
            'stop_yaw_rps', 'stop_hold_s', 'heartbeat_timeout_s', 'frame_timeout_s', 'status_poll_interval_s')
OPTIONAL_POSITIVE = {'start_arrival_tolerance_m'}
CONTROL_KEYS = set(POSITIVE) | OPTIONAL_POSITIVE | {
    'confirm_motion_stop', 'vla_waypoint_index', 'odometry_source',
    'vla_enabled', 'vla_max_cycles', 'vla_waypoint_scale', 'velocity_limits',
    'observation_window_frames', 'planner_history_images'}
ROBOT_KEYS = CONTROL_KEYS | {'url', 'network_interface', 'state_topic', 'camera', 'instruction',
    'transport', 'ssh', 'sdk_ready_status_codes'}


def validate_config(config):
    if type(config.get('planner_history_images', 4)) is not int or not 1 <= config.get('planner_history_images', 4) <= 32:
        raise ValueError('planner_history_images must be an integer between 1 and 32')
    if type(config.get('observation_window_frames', 16)) is not int or config.get('observation_window_frames', 16) not in (16, 32):
        raise ValueError('observation_window_frames must be 16 or 32')
    unknown = set(config) - ROBOT_KEYS
    if unknown:
        raise ValueError('unknown robot setting(s): ' + ', '.join(sorted(unknown)))
    codes = config.get('sdk_ready_status_codes', [0])
    if (not isinstance(codes, list) or not codes
            or any(type(code) is not int or not 0 <= code <= 0xffffffff for code in codes)):
        raise ValueError('robot.sdk_ready_status_codes must list uint32 firmware status codes')
    transport = config.get('transport', 'dds')
    if transport not in ('dds', 'ssh'):
        raise ValueError('robot.transport must be dds or ssh')
    if transport == 'ssh':
        ssh = config.get('ssh')
        allowed = {'host', 'pose_command', 'python', 'sdk_setup', 'peer', 'deadman_s', 'startup_timeout_s', 'batch_mode', 'clock_drift_ppm', 'password', 'clock_timeout_s'}
        if not isinstance(ssh, dict) or set(ssh) - allowed:
            raise ValueError('invalid robot.ssh settings')
        host = ssh.get('host')
        if not isinstance(host, str) or not host or host.startswith('-') or any(c.isspace() for c in host):
            raise ValueError('robot.ssh.host must be an SSH host or user@host')
        for key in ('pose_command', 'python', 'peer'):
            if key in ssh and (not isinstance(ssh[key], str) or not ssh[key].strip()):
                raise ValueError('robot.ssh.' + key + ' must be a nonempty string')
        if type(ssh.get('batch_mode', False)) is not bool:
            raise ValueError('robot.ssh.batch_mode must be boolean')
        if 'password' in ssh:
            password = ssh['password']
            if not isinstance(password, str) or not password or '\n' in password or '\r' in password:
                raise ValueError('robot.ssh.password must be a nonempty single-line string')
            if ssh.get('batch_mode', False):
                raise ValueError('robot.ssh.password requires batch_mode=false')
        sdk_setup = ssh.get('sdk_setup', [])
        if not isinstance(sdk_setup, list) or any(not isinstance(p, str) or not p.strip() for p in sdk_setup):
            raise ValueError('robot.ssh.sdk_setup must list remote SDK environment scripts')
        for key, default in (('deadman_s', .5), ('startup_timeout_s', 15), ('clock_drift_ppm', 1000.), ('clock_timeout_s', config['rpc_timeout_s'])):
            value = ssh.get(key, default)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError('robot.ssh.' + key + ' must be positive and finite')
        if ssh.get('deadman_s', .5) <= config['period_s']:
            raise ValueError('SSH deadman_s must exceed period_s')
        if config.get('state_topic') != 'rt/sportmodestate':
            raise ValueError('SSH pose reader requires rt/sportmodestate')
    if config.get('odometry_source') not in ('sdk', 'external'):
        raise ValueError('odometry_source must be sdk or external')
    if type(config.get('vla_enabled')) is not bool:
        raise ValueError('vla_enabled must be boolean')
    if config.get('vla_enabled') and (type(config.get('vla_max_cycles')) is not int or not 1 <= config['vla_max_cycles'] <= 16):
        raise ValueError('vla_max_cycles must be in [1, 16]')
    index = config.get('vla_waypoint_index', 1)
    if type(index) is not int or not 0 <= index <= 7:
        raise ValueError('vla_waypoint_index must be an integer in [0, 7]')
    scale = config.get('vla_waypoint_scale', [1., 1., 1.] if not config['vla_enabled'] else None)
    if (not isinstance(scale, list) or len(scale) != 3 or
            any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 for v in scale)):
        raise ValueError('vla_waypoint_scale must contain three positive finite gains')
    for key in POSITIVE:
        if key.startswith('vla_') and not config['vla_enabled']:
            continue
        value = config.get(key)
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
            raise ValueError('robot.' + key + ' must be a positive finite number')
    if config['min_turn_deg'] > 360:
        raise ValueError('robot.min_turn_deg must not exceed 360 degrees')
    for key in sorted(OPTIONAL_POSITIVE):
        if key in config:
            value = config[key]
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
                raise ValueError('robot.' + key + ' must be a positive finite number')
    if type(config.get('confirm_motion_stop', True)) is not bool:
        raise ValueError('robot.confirm_motion_stop must be boolean')
    if max(config['sdk_time_latency_bound_s'], config['camera_time_latency_bound_s']) >= config['max_age_s']:
        raise ValueError('source latency bounds must be smaller than max_age_s')
    for key in ('network_interface', 'state_topic'):
        if not isinstance(config.get(key), str) or not config[key].strip():
            raise ValueError('robot.' + key + ' is required')
    limits = config.get('velocity_limits')
    axes = {'forward_mps', 'lateral_mps', 'yaw_rps'}
    if not isinstance(limits, dict) or set(limits) != axes:
        raise ValueError('velocity_limits requires forward_mps, lateral_mps and yaw_rps')
    for axis, bounds in limits.items():
        if (not isinstance(bounds, list) or len(bounds) != 2
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in bounds)
                or not bounds[0] <= 0 <= bounds[1] or bounds[0] >= bounds[1]):
            raise ValueError('velocity_limits.' + axis + ' must be [min, max] containing zero')
    camera = config.get('camera', {})
    if set(camera) - {'serial', 'width', 'height', 'fps', 'stream_fps', 'camera_to_body', 'transport', 'command'}:
        raise ValueError('unknown robot.camera setting')
    if camera.get('transport', 'local') not in ('local', 'ssh'):
        raise ValueError('robot.camera.transport must be local or ssh')
    if camera.get('transport') == 'ssh' and transport != 'ssh':
        raise ValueError('SSH camera requires robot.transport: ssh')
    if 'command' in camera and (not isinstance(camera['command'], str) or not camera['command'].strip()):
        raise ValueError('robot.camera.command must be a nonempty path')
    for key in ('width', 'height', 'fps'):
        if type(camera.get(key)) is not int or camera[key] <= 0:
            raise ValueError('robot.camera.' + key + ' must be a positive integer')
    if 'stream_fps' in camera:
        stream_fps = camera['stream_fps']
        if camera.get('transport') != 'ssh' or type(stream_fps) is not int or not 1 <= stream_fps <= camera['fps']:
            raise ValueError('robot.camera.stream_fps requires SSH and an integer between 1 and camera.fps')
    if 'camera_to_body' not in camera:
        raise ValueError('camera_to_body calibration is required')
