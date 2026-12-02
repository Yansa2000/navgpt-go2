"""Immutable model request snapshots with content-addressed image evidence."""
import base64
import hashlib
import json
import re
import uuid
from pathlib import Path


def execution_status(decoded, is_error=False):
    """Execution evidence is independent of transport and task success."""
    if is_error or any(item.get('isError') or item.get('error') or item.get('stop_confirmed') is False
                       for item in decoded):
        return 'failed'
    statuses = [item['status'] for item in decoded
                if item.get('status') in ('succeeded', 'failed', 'partial', 'blocked', 'cancelled', 'busy')]
    for status in ('failed', 'cancelled', 'blocked', 'partial', 'busy'):
        if status in statuses:
            return status
    if any(item.get('arrived') is False for item in decoded):
        return 'partial'
    if statuses or any(item.get('ended') is True and item.get('stop_confirmed') is True for item in decoded):
        return 'succeeded'
    return 'unknown'


def save_input(directory, payload, save_images=True):
    directory = Path(directory) / 'planner_inputs'
    directory.mkdir(exist_ok=True)
    request_id = uuid.uuid4().hex

    def snapshot(value):
        if isinstance(value, dict):
            return {key: snapshot(item) for key, item in value.items()}
        if isinstance(value, list):
            return [snapshot(item) for item in value]
        if isinstance(value, str):
            match = re.fullmatch(r'data:image/(jpeg|png|webp|gif);base64,(.*)', value, re.DOTALL)
            if match:
                blob = base64.b64decode(match[2], validate=True)
                digest = hashlib.sha256(blob).hexdigest()
                name = digest + '.' + ('jpg' if match[1] == 'jpeg' else match[1])
                if not save_images:
                    return 'artifact-unavailable:' + name
                target = directory / name
                if not target.exists():
                    target.write_bytes(blob)
                return 'artifact:' + name
        return value

    record = dict(request_id=request_id, input=snapshot(payload), images_saved=save_images,
                  image_encoding='artifact:<sha256>.<extension>; artifact-unavailable means image recording disabled')
    (directory / (request_id + '.json')).write_text(json.dumps(record, ensure_ascii=False), encoding='utf-8')
    return request_id


def artifact_path(directory, name):
    if not re.fullmatch(r'(?:[0-9a-f]{32}\.json|[0-9a-f]{64}\.(?:jpg|png|webp|gif))', name):
        raise ValueError('invalid planner evidence name')
    base = directory / 'planner_inputs'
    target = base / name
    if base.is_symlink() or target.is_symlink():
        raise ValueError('invalid planner evidence path')
    return target
