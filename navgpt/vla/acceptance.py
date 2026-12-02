"""Single-front model acceptance, isolated from robot motion and Planner tasks."""
import base64
import hashlib
import json
import math
from pathlib import Path
import time
from urllib.request import Request, build_opener, ProxyHandler

PROTOCOL = 'go2-single-front-v1'
BEHAVIORS = {'forward', 'left', 'right', 'stop'}


def waypoints(value):
    if (not isinstance(value, list) or len(value) != 8 or
            any(not isinstance(w, (list, tuple)) or len(w) != 3 or
                any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                    for v in w) for w in value)):
        raise ValueError('expected eight finite numeric (x, y, yaw) waypoints')
    return value


def check_info(info, options, scale, require_passed=None):
    """Fail closed against the loaded model and the acceptance of this service instance."""
    if info.get('view_num') != 1 or info.get('view_names') != ['front'] or not info.get('raw_waypoint_prediction'):
        raise ValueError('VLA requires one front view and raw waypoint prediction')
    if info.get('waypoint_frame') != 'camera_forward_left' or info.get('waypoint_units') != 'metres_radians':
        raise ValueError('VLA waypoint coordinate convention mismatch')
    if info.get('model_path') != str(Path(options['model_path']).expanduser().resolve()):
        raise ValueError('VLA loaded model_path differs from configs/paths.yaml checkpoint')
    for key, default in (('camera_names', ['Front View']), ('camera_weights', [1.]),
                         ('max_nav_vis_tokens', 3072), ('frame_cache', 'precompute')):
        if info.get(key) != options.get(key, default):
            raise ValueError('VLA inference setting mismatch: ' + key)
    if require_passed is None:
        require_passed = options.get('require_acceptance', True)
    if options.get('require_acceptance') is False and info.get('acceptance_required') is True:
        raise ValueError('VLA service still requires acceptance; restart with require_acceptance=false')
    if require_passed:
        if info.get('acceptance_required') is not True:
            raise ValueError('VLA service must enforce model acceptance for Go2')
        report = info.get('acceptance') or {}
        if (not info.get('instance_id') or report.get('instance_id') != info['instance_id'] or
                report.get('protocol') != PROTOCOL or report.get('passed') is not True or
                report.get('scope') != 'scenario_checks' or
                set(report.get('behaviors', [])) != BEHAVIORS or report.get('waypoint_scale') != scale):
            raise ValueError('VLA model acceptance missing, failed, or waypoint scale changed; run accept-go2-vla')
        if not info.get('checkpoint_validation'):
            raise ValueError('VLA checkpoint has not been validated')


def run_cases(agent, cases, scale, decode):
    """Exercise real preprocessing, history, action head and calibrated waypoint expectations."""
    if not isinstance(cases, list) or not 1 <= len(cases) <= 32:
        raise ValueError('cases must contain 1..32 scenarios')
    if (not isinstance(scale, list) or len(scale) != 3 or
            any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 for v in scale)):
        raise ValueError('waypoint_scale requires three positive finite numbers')
    results = []
    try:
        for case in cases:
            if not isinstance(case, dict):
                raise ValueError('each scenario must be a mapping')
            result = dict(name=case.get('name'), behavior=case.get('behavior'), passed=False, predictions=[])
            results.append(result)
            try:
                steps = case.get('steps')
                if not isinstance(steps, list) or not 2 <= len(steps) <= 16:
                    raise ValueError('each scenario needs 2..16 successive front frames to exercise history')
                if case.get('behavior') not in BEHAVIORS | {'smoke'}:
                    raise ValueError('behavior must be forward, left, right, stop or smoke')
                agent.reset()
                started = time.monotonic()
                for index, step in enumerate(steps):
                    if not isinstance(step, dict):
                        raise ValueError('each step must be a mapping')
                    if not isinstance(step.get('instruction'), str) or not step['instruction'].strip():
                        raise ValueError('each step requires an instruction')
                    images = decode({'rgb_front': step['rgb_front'], 'view_num': 1})
                    navigation = waypoints(agent.act(images, step['instruction']))
                    if len(agent.rgb_lists) != 1 or len(agent.rgb_lists[0]) != index+1:
                        raise ValueError('single-front history length mismatch')
                    result['predictions'].append(dict(navigation=navigation, history_frames=index+1,
                        image_sha256=hashlib.sha256(base64.b64decode(step['rgb_front'], validate=True)).hexdigest()))
                calibrated = [[v*g for v, g in zip(w, scale)] for w in navigation]
                waypoints(calibrated)
                x, y, yaw = calibrated[1]
                stop = math.hypot(*calibrated[-1][:2]) < .25 and abs(calibrated[-1][2]) < math.pi/6
                behavior = case['behavior']
                checks = {'smoke': True, 'stop': stop,
                          'forward': not stop and x > .03 and abs(y) < x,
                          'left': not stop and (y > .03 or yaw > .03),
                          'right': not stop and (y < -.03 or yaw < -.03)}
                if not checks[behavior]:
                    raise ValueError('predicted direction/stop disagrees with scenario: ' + behavior)
                if behavior != 'smoke':
                    expected = case.get('expected', {})
                    if set(expected) != {'x_m', 'y_m', 'yaw_rad'}:
                        raise ValueError('scenario needs measured x_m/y_m/yaw_rad intervals for waypoint[1]')
                    for key, value in zip(('x_m', 'y_m', 'yaw_rad'), (x, y, yaw)):
                        interval = expected[key]
                        if (not isinstance(interval, list) or len(interval) != 2 or
                                any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in interval)
                                or not interval[0] <= interval[1]):
                            raise ValueError('invalid expected interval: '+key)
                        if not interval[0] <= value <= interval[1]:
                            raise ValueError('waypoint[1] outside measured interval: '+key)
                result.update(passed=True, elapsed_s=time.monotonic()-started)
            except Exception as exc:
                result['error'] = str(exc)
    finally:
        agent.reset()  # No acceptance observations may leak into a navigation task.
    behaviors = sorted({r['behavior'] for r in results if r['behavior'] in BEHAVIORS})
    qualified = set(behaviors) == BEHAVIORS and all(r['passed'] for r in results)
    return dict(protocol=PROTOCOL, passed=qualified, scope='scenario_checks' if qualified else 'smoke_or_failed',
                behaviors=behaviors, waypoint_scale=scale, cases=results)


def accept(settings, cases_path, output):
    """CLI client: local image paths are relative to the case file; model stays on its GPU host."""
    import yaml
    if settings.data.get('platform') != 'go2' or not settings.section('robot').get('vla_enabled'):
        raise ValueError('accept-go2-vla requires Go2 with vla_enabled=true')
    options = settings.vla_options()
    scale = settings.section('robot')['vla_waypoint_scale']
    opener = build_opener(ProxyHandler({}))
    url = settings.section('vla')['url'].rstrip('/')
    def request(path, data=None):
        body = None if data is None else json.dumps(data, allow_nan=False).encode()
        with opener.open(Request(url+path, data=body, headers={'Content-Type': 'application/json'}), timeout=600) as reply:
            return json.load(reply)
    check_info(request('/info'), options, scale, require_passed=False)
    path = Path(cases_path).resolve()
    cases = yaml.safe_load(path.read_text())['cases']
    for case in cases:
        for step in case['steps']:
            image = (path.parent / step.pop('image')).resolve()
            step['rgb_front'] = base64.b64encode(image.read_bytes()).decode()
    report = request('/acceptance', dict(cases=cases, waypoint_scale=scale))
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    if not report.get('passed'):
        raise ValueError('model acceptance did not pass; inspect '+str(destination))
    check_info(request('/info'), options, scale)
    return report
