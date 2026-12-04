"""Read-only observation recording for the existing results viewer."""
import asyncio
import base64
import json
import hashlib
import time

from navgpt.planner.tools.frame_store import save_frame
from navgpt.timing import requests


def atomic_write(path, data):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_bytes(data)
    temporary.replace(path)


class TurnCapture:
    def __init__(self):
        self.cursor = 0
        self.status = None

    def record(self, root, batch):
        status = (batch.get('ready'), batch['error'])
        if batch['samples'] or batch['dropped'] or status != self.status:
            with (root / 'turn_capture.jsonl').open('a', encoding='utf-8') as log:
                log.write(json.dumps(batch, ensure_ascii=False) + '\n')
        self.cursor = batch['next_cursor']
        self.status = status


def archive_keyframes(cfg, root, task_id, places):
    for place in places:
        if place.get('kind') not in ('start', 'turn') and not place.get('name'):
            continue
        observation_id = place.get('observation_id')
        if type(observation_id) is not int or observation_id < 0:
            continue
        target = root / f'keyframe_{observation_id}.png'
        if target.is_file():
            continue
        try:
            reply = requests.get(
                cfg.env_url.rstrip('/') + '/monitor/keyframe',
                params={'task_id': task_id, 'observation_id': observation_id},
                timeout=2, proxies={'http': '', 'https': ''})
            reply.raise_for_status()
            if reply.content.startswith(b'\x89PNG\r\n\x1a\n'):
                save_frame(target, reply.content)
        except (requests.RequestException, OSError):
            continue


def archive_map(cfg, root, state):
    folder = root / 'maps'
    folder.mkdir(exist_ok=True)
    identity = hashlib.sha256(state['task_id'].encode()).hexdigest()
    path = folder / f'{identity}.json'
    try:
        previous = json.loads(path.read_text())
    except (OSError, ValueError):
        previous = {}
    try:
        meta = json.loads((root / 'task.json').read_text())
    except (OSError, ValueError):
        meta = {}
    snapshot = dict(task_id=state['task_id'],
                    instruction=getattr(cfg, 'robot_instruction', ''),
                    instruction_round=previous.get('instruction_round', meta.get('instruction_round', 0)),
                    state={key: state[key] for key in (
                        'task_id', 'places', 'trajectory', 'pose', 'frame_id', 'recorded_at',
                        'navigation_valid', 'place_error') if key in state})
    atomic_write(path, json.dumps(snapshot).encode())


async def record_once(cfg, root, task_id, capture=None):
    try:
        started = time.monotonic()
        params = {'task_id': task_id, 'image': '1' if cfg.live else '0'}
        if capture is not None:
            params['turn_cursor'] = capture.cursor
        reply = await asyncio.to_thread(
            requests.get, cfg.env_url.rstrip('/') + '/monitor',
            params=params,
            timeout=2, proxies={'http': '', 'https': ''})
        reply.raise_for_status()
        state = reply.json()
        if state.get('task_id') != task_id:
            raise ValueError('observation belongs to another task')
        batch = state.pop('turn_capture', None)
        if capture is not None and batch is not None:
            capture.record(root, batch)
        # Ages are durations, so this also works when robot/driver clocks differ.
        for key in ('frame_age_s', 'pose_age_s', 'place_map_age_s', 'battery_age_s'):
            if state.get(key) is not None:
                state[key] += time.monotonic()-started
        rgb = state.pop('rgb', None)
        if rgb:
            atomic_write(root / 'camera.jpg', base64.b64decode(rgb, validate=True))
            state['camera_file'] = 'camera.jpg'
        state['recorded_at'] = time.time()
        atomic_write(root / 'monitor.json', json.dumps(state).encode())
        await asyncio.to_thread(archive_keyframes, cfg, root, task_id, state.get('places', []))
        await asyncio.to_thread(archive_map, cfg, root, state)
        last_move = state.get('last_move') or {}
        if ('turn_diagnostics_status' in state and
                ('turn_diagnostics' in last_move or state.get('sensor_error') or
                 state['turn_diagnostics_status'].get('sdk_error') or
                 state['turn_diagnostics_status'].get('control_fault'))):
            sample = {key: state[key] for key in (
                'recorded_at', 'observed_at', 'pose', 'pose_age_s', 'last_move',
                'motion_active', 'cancelled', 'locked', 'ended', 'sensor_error',
                'stop', 'turn_diagnostics_status',
            ) if key in state}
            with (root / 'turn_diagnostics.jsonl').open('a', encoding='utf-8') as log:
                log.write(json.dumps(sample, ensure_ascii=False) + '\n')
    except Exception as exc:
        # Observing must never interrupt the task or keep its heartbeat alive.
        try:
            atomic_write(root / 'monitor_error.json', json.dumps(
                dict(error=str(exc), at=time.time())).encode())
        except OSError:
            pass
    else:
        try:
            (root / 'monitor_error.json').unlink(missing_ok=True)
        except OSError:
            pass


async def record(cfg, root, task_id, capture=None):
    while True:
        await record_once(cfg, root, task_id, capture)
        await asyncio.sleep(1)
