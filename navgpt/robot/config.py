"""Go2 configuration validation without hardware imports."""
import math
import hashlib
import json
import sys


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
POSITIVE = ('place_spacing_m', 'remote_max_age_s', 'sdk_time_latency_bound_s', 'camera_time_latency_bound_s', 'clock_jump_s',
            'rgbd_max_skew_s', 'pose_pair_max_error_s', 'odometry_max_speed_mps',
            'odometry_max_yaw_rps', 'odometry_jump_margin_m', 'odometry_jump_margin_rad',
            'vla_request_timeout_s', 'vla_call_timeout_s', 'vla_prediction_max_age_s',
            'vla_pose_drift_m', 'vla_pose_drift_rad',
            'rpc_timeout_s', 'max_velocity_mps', 'max_yaw_rps', 'period_s',
            'action_timeout_s', 'max_age_s', 'retrace_segment_max_m',
            'position_tolerance_m',
            'yaw_tolerance_rad', 'heading_limit_rad', 'lateral_tolerance_m',
            'stop_timeout_s', 'stop_velocity_mps', 'stop_yaw_rps', 'stop_hold_s',
            'heartbeat_timeout_s', 'feedback_recovery_timeout_s', 'turn_no_progress_timeout_s', 'turn_progress_min_deg',
            'frame_timeout_s')
OPTIONAL_POSITIVE = {'min_lateral_velocity_mps', 'max_lateral_velocity_mps', 'max_lateral_distance_m',
                     'lateral_heading_limit_deg', 'lateral_forward_drift_m', 'lateral_position_tolerance_m',
                     'progress_epsilon', 'no_progress_speed_epsilon_mps', 'no_progress_command_tolerance',
                     'start_arrival_tolerance_m', 'observation_hz', 'observation_min_interval_s'}
CONTROL_KEYS = set(POSITIVE) | OPTIONAL_POSITIVE | {'confirm_motion_stop', 'vla_max_turn_rad',
                                     'vla_waypoint_index', 'vla_min_turn_deg', 'relative_min_turn_deg', 'turn_diagnostics',
'rotation_clearance_confirmed', 'odometry_source',
                                     'vla_enabled', 'vla_max_cycles', 'vla_waypoint_scale',
                                     'vla_position_gain', 'vla_min_velocity_mps', 'turn_yaw_gain', 'min_turn_yaw_rps', 'position_gain', 'min_velocity_mps',
                                     'remote_topic', 'remote_takeover_key_mask', 'remote_axis_deadzone',
                                     'place_snap_frac', 'place_max_nodes', 'require_remote_feedback', 'observation_window_frames',
                                     'planner_history_images', 'no_progress_command_count'}
ROBOT_KEYS = CONTROL_KEYS | {'url', 'network_interface', 'state_topic', 'camera', 'instruction', 'transport', 'ssh',
                             'sdk_ready_status_codes', 'body_dimensions_m', 'forward_clearance'}


def validate_config(config):
    if 'no_progress_timeout_s' in config:
        raise ValueError('no_progress_timeout_s has been replaced by no_progress_command_count')
    if type(config.get('no_progress_command_count', 10)) is not int or config.get('no_progress_command_count', 10) < 1:
        raise ValueError('no_progress_command_count must be a positive integer')
    if type(config.get('planner_history_images', 4)) is not int or not 1 <= config.get('planner_history_images', 4) <= 32:
        raise ValueError('planner_history_images must be an integer between 1 and 32')
    if type(config.get('observation_window_frames', 16)) is not int or config.get('observation_window_frames', 16) not in (16, 32):
        raise ValueError('observation_window_frames must be 16 or 32')
    unknown = set(config) - ROBOT_KEYS
    if unknown:
        raise ValueError('unknown robot setting(s): ' + ', '.join(sorted(unknown)))
    if 'body_dimensions_m' in config:
        dimensions = config['body_dimensions_m']
        axes = ('length', 'width', 'height')
        if not isinstance(dimensions, dict) or set(dimensions) != set(axes):
            raise ValueError('robot.body_dimensions_m must contain length, width and height')
        for axis in axes:
            value = dimensions[axis]
            if type(value) not in (int, float) or not 0 < value <= sys.float_info.max:
                raise ValueError(f'robot.body_dimensions_m.{axis} must be a positive finite number in metres')

    if 'forward_clearance' in config:
        clearance = config['forward_clearance']
        if 'body_dimensions_m' not in config:
            raise ValueError('robot.forward_clearance requires body_dimensions_m')
        if not isinstance(clearance, dict) or set(clearance) != {'floor_z_m', 'margin_m', 'min_depth_m'}:
            raise ValueError('robot.forward_clearance requires floor_z_m, margin_m and min_depth_m')
        for key, value in clearance.items():
            if (type(value) not in (int, float) or not abs(value) <= sys.float_info.max
                    or (key != 'floor_z_m' and value <= 0)):
                raise ValueError(f'robot.forward_clearance.{key} must be finite, and margins and minimum depth must be positive')

    if type(config.get('turn_diagnostics', False)) is not bool:
        raise ValueError('robot.turn_diagnostics must be boolean')
    if type(config.get('require_remote_feedback', True)) is not bool:
        raise ValueError('robot.require_remote_feedback must be boolean')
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
    if type(config.get('place_max_nodes')) is not int or config['place_max_nodes']<0:
        raise ValueError('place_max_nodes must be a nonnegative integer (0 = unlimited)')
    snap=config.get('place_snap_frac')
    if isinstance(snap,bool) or not isinstance(snap,(int,float)) or not 0<snap<1:
        raise ValueError('place_snap_frac must be in (0,1)')
    if config.get('odometry_source') not in ('sdk', 'external'):
        raise ValueError('odometry_source must be sdk or external')
    if type(config.get('vla_enabled')) is not bool:
        raise ValueError('vla_enabled must be boolean')
    if config.get('vla_enabled') and (type(config.get('vla_max_cycles')) is not int or not 1 <= config['vla_max_cycles'] <= 16):
        raise ValueError('vla_max_cycles must be in [1, 16]')
    index = config.get('vla_waypoint_index', 1)
    if type(index) is not int or not 0 <= index <= 7:
        raise ValueError('vla_waypoint_index must be an integer in [0, 7]')
    turn_gain = config.get('turn_yaw_gain', 1.0)
    if (isinstance(turn_gain, bool) or not isinstance(turn_gain, (int, float))
            or not math.isfinite(turn_gain) or turn_gain <= 0):
        raise ValueError('turn_yaw_gain must be positive and finite')
    turn_minimum = config.get('min_turn_yaw_rps', 0.0)
    if (isinstance(turn_minimum, bool) or not isinstance(turn_minimum, (int, float))
            or not math.isfinite(turn_minimum)
            or not 0 <= turn_minimum <= config['max_yaw_rps']):
        raise ValueError('min_turn_yaw_rps must be between zero and max_yaw_rps')
    for gain_key, minimum_key in (('position_gain', 'min_velocity_mps'),
                                  ('vla_position_gain', 'vla_min_velocity_mps')):
        gain = config.get(gain_key, 1.0)
        if isinstance(gain, bool) or not isinstance(gain, (int, float)) or not math.isfinite(gain) or gain <= 0:
            raise ValueError(gain_key + ' must be positive and finite')
        minimum = config.get(minimum_key, 0.0)
        if (isinstance(minimum, bool) or not isinstance(minimum, (int, float))
                or not math.isfinite(minimum) or not 0 <= minimum <= config['max_velocity_mps']):
            raise ValueError(minimum_key + ' must be between zero and max_velocity_mps')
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
    for key in sorted(OPTIONAL_POSITIVE):
        if key in config:
            value = config[key]
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
                raise ValueError('robot.' + key + ' must be a positive finite number')
    if type(config.get('confirm_motion_stop', True)) is not bool:
        raise ValueError('robot.confirm_motion_stop must be boolean')
    lateral_limit = config.get('max_lateral_velocity_mps', .15)
    if 'min_lateral_velocity_mps' in config and config['min_lateral_velocity_mps'] > min(lateral_limit, config['max_velocity_mps']):
        raise ValueError('min_lateral_velocity_mps exceeds the configured speed limit')
    vla_turn_limit = config.get('vla_max_turn_rad')
    if vla_turn_limit is not None and (isinstance(vla_turn_limit, bool) or not isinstance(vla_turn_limit, (int, float))
                                      or not math.isfinite(vla_turn_limit) or vla_turn_limit <= 0):
        raise ValueError('robot.vla_max_turn_rad must be null or a positive finite number')
    for key, max_turn_rad in (('vla_min_turn_deg', math.inf if vla_turn_limit is None else vla_turn_limit),
                              ('relative_min_turn_deg', math.tau)):
        min_turn_deg = config.get(key, 0.0)
        if (isinstance(min_turn_deg, bool) or not isinstance(min_turn_deg, (int, float))
                or not math.isfinite(min_turn_deg) or min_turn_deg < 0):
            raise ValueError(f'robot.{key} must be a nonnegative finite number')
        if min_turn_deg and math.radians(min_turn_deg) + config['yaw_tolerance_rad'] > max_turn_rad:
            raise ValueError(f'robot.{key} plus yaw tolerance exceeds the turn limit of {math.degrees(max_turn_rad):g} degrees')
    if max(config['sdk_time_latency_bound_s'], config['camera_time_latency_bound_s']) >= config['max_age_s']:
        raise ValueError('source latency bounds must be smaller than max_age_s')
    if not isinstance(config.get('rotation_clearance_confirmed'), bool):
        raise ValueError('rotation_clearance_confirmed must be boolean')
    if type(config.get('remote_takeover_key_mask')) is not int or not 1 <= config['remote_takeover_key_mask'] <= 65535:
        raise ValueError('remote_takeover_key_mask must be a nonzero uint16')
    deadzone = config.get('remote_axis_deadzone')
    if isinstance(deadzone, bool) or not isinstance(deadzone, (int, float)) or not 0 < deadzone < 1:
        raise ValueError('remote_axis_deadzone must be in (0, 1)')
    for key in ('network_interface', 'state_topic', 'remote_topic'):
        if not isinstance(config.get(key), str) or not config[key].strip():
            raise ValueError('robot.' + key + ' is required')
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
