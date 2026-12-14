"""Small model-facing observations; service telemetry and journals stay intact."""


def rounded(value):
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, dict):
        return {key: rounded(item) for key, item in value.items()}
    if isinstance(value, list):
        return [rounded(item) for item in value]
    return value


def pose_summary(pose):
    if not isinstance(pose, dict):
        return pose
    return {key: pose[key] for key in ('x', 'y', 'yaw', 'frame_id') if key in pose}


def action_summary(action):
    out = {key: action[key] for key in ('action_id', 'tool', 'status', 'inputs') if key in action}
    if isinstance(action.get('result'), dict):
        result = action['result']
        fields = ('status', 'reason', 'ended', 'success', 'arrived', 'went_to_place',
                  'requested_motion', 'target_motion',
                  'actual_distance_m', 'actual_turn_deg', 'position_error_m',
                  'arrival_tolerance_m', 'route_m', 'retraced_m', 'stop_confirmed',
                  'stop_command_sent', 'stop_reason', 'stalled', 'no_progress_count',
                  'consecutive_navigation_failures', 'failure_limit_reached', 'failure_limit_reason',
                  'continuation_required', 'waiting_for_observation')
        out['result'] = {key: result[key] for key in fields if key in result}
        if 'final_pose' in result:
            out['result']['final_pose'] = pose_summary(result['final_pose'])
        if action.get('tool') == 'navigate_to_node':
            for key in ('route', 'planned_trajectory', 'trajectory', 'target_xy', 'next_waypoint'):
                if key in result:
                    out['result'][key] = result[key]
    return rounded(out)


def observation_summary(observation, actions=None):
    fields = ('observation_id', 'historical', 'node_id', 'node_kind', 'name', 'caption', 'status', 'reason',
              'sampled_monotonic', 'pose_pairing', 'pose_pair_max_error_s', 'clock_error_s',
              'pose_context_fresh', 'capabilities', 'motion_active', 'ended', 'cancelled', 'observation_error',
              'observation_available', 'frame_source_age_s', 'frame_receive_age_s', 'rgb_last_rejection',
              'stop', 'sensor_error', 'place_error', 'navigation_valid', 'takeover_reason',
              'start_distance_m', 'start_arrival_tolerance_m', 'at_start')
    out = {key: observation[key] for key in fields if key in observation}
    pose = observation.get('pose') or observation.get('paired_pose')
    if pose is None and observation.get('pose_context_fresh'):
        pose = observation.get('pose_context')
    if pose is not None:
        out['pose'] = pose_summary(pose)
    if 'places' in observation:
        fields = ('id', 'xy', 'name', 'caption', 'kind', 'visits', 'straight_m', 'route_m',
                  'route', 'has_image', 'observation_id', 'clause', 'anchor')
        out['places'] = [{key: place[key] for key in fields if key in place}
                         for place in observation['places']]
    if actions is None:
        actions = observation.get('actions', [])
    if actions:
        out['actions'] = [action_summary(action) for action in actions]
    return rounded(out)
