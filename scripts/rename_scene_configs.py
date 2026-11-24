"""Rename custom scene profiles after running scene56 planners finish.

Run with the planner Python (PyYAML required). No services are stopped. Existing
output directories remain historical records; new profile names use new outputs.
"""
import argparse
import datetime
import json
import os
from pathlib import Path
import time
import yaml

ROOT = Path(__file__).resolve().parents[1]
MAPPING = {
    'navgpt3_outdoor': 'scene58_codex',
    'navgpt3_outdoor_qwen': 'scene58_qwen',
    'scene16_long_patrol_codex': 'scene16_codex',
    'scene16_long_patrol_qwen': 'scene16_qwen',
    'scene56_long_patrol_codex': 'scene56_codex',
    'scene56_long_patrol_qwen': 'scene56_qwen',
}


def active_scene56():
    result = []
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        try:
            args = (proc / 'cmdline').read_bytes().split(b'\0')
        except (OSError, PermissionError):
            continue
        # Match actual argv entries, not shell wrappers containing this text.
        if b'run' in args and any(b'scene56' in arg and arg.endswith(b'.yaml') for arg in args):
            result.append(int(proc.name))
    return result


def migrate():
    directory = ROOT / 'configs/experiments/vln'
    changes = []
    for old, new in MAPPING.items():
        source, target = directory / (old + '.yaml'), directory / (new + '.yaml')
        if not source.exists():
            if target.exists():
                continue
            raise RuntimeError('Missing source and target: ' + str(source))
        if target.exists():
            raise RuntimeError('Refusing to overwrite: ' + str(target))
        data = yaml.safe_load(source.read_text())
        data['name'] = new
        if old.startswith('navgpt3_outdoor'):
            data['dataset']['episodes_file'] = str(ROOT / 'data/tasks/scene58_episodes.json')
            data['dataset']['ground_truth_file'] = str(ROOT / 'data/tasks/scene58_gt.json')
        changes.append((source, target, yaml.safe_dump(data, sort_keys=False, allow_unicode=True)))
    if active_scene56():
        raise RuntimeError('A scene56 planner started before migration; rerun with --wait')
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    backup = ROOT / 'outputs/config_migration' / stamp
    backup.mkdir(parents=True, exist_ok=True)
    for source, target, content in changes:
        (backup / source.name).write_bytes(source.read_bytes())
        temporary = target.with_suffix('.yaml.tmp')
        temporary.write_text(content)
        os.chmod(temporary, source.stat().st_mode & 0o777)
        temporary.replace(target)
        source.unlink()
    # Update prose only after every new profile exists.
    for path in (ROOT / 'docs').glob('*.md'):
        text = path.read_text()
        for old, new in sorted(MAPPING.items(), key=lambda item: -len(item[0])):
            text = text.replace(old + '.yaml', new + '.yaml')
        text = text.replace('scene16_long_patrol_{codex,qwen}.yaml', 'scene16_{codex,qwen}.yaml')
        text = text.replace('scene56_long_patrol_{codex,qwen}.yaml', 'scene56_{codex,qwen}.yaml')
        text = text.replace('vln_navgpt3_outdoor_qwen', 'scene58_qwen')
        text = text.replace('vln_navgpt3_outdoor', 'scene58_codex')
        if text != path.read_text():
            path.write_text(text)
    # Remove obsolete scene58 aliases only when no remaining YAML references them.
    paths = ROOT / 'configs/paths.yaml'
    if paths.exists():
        data = yaml.safe_load(paths.read_text())
        references = '\n'.join(p.read_text() for p in directory.glob('*.yaml'))
        for alias in ('outdoor_custom', 'outdoor_custom_gt'):
            if alias not in references:
                data.get('episodes', {}).pop(alias, None)
        if not data.get('episodes'):
            data.pop('episodes', None)
        (backup / 'paths.yaml').write_bytes(paths.read_bytes())
        paths.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    report = {'status': 'complete', 'mapping': MAPPING, 'backup': str(backup),
              'historical_outputs_renamed': False}
    (ROOT / 'outputs/config_migration/status.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--wait', action='store_true', help='wait until all scene56 run commands exit')
    args = parser.parse_args()
    if not args.apply:
        print(json.dumps({'mapping': MAPPING, 'active_scene56': active_scene56()}, indent=2))
    else:
        while active_scene56():
            if not args.wait:
                raise SystemExit('scene56 is running; use --wait or retry after it finishes')
            print('Waiting for scene56 planners: ' + str(active_scene56()), flush=True)
            time.sleep(15)
        migrate()
