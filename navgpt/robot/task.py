"""Physical task lifecycle with per-instruction measurements and user verification."""
import asyncio
import json
import os
import signal
from pathlib import Path
import subprocess
import sys
import time
import uuid
from dataclasses import replace

from navgpt.timing import requests
from .policy import startup_timeout_s
from .monitor import atomic_write

# Robot control stays on the configured control network, independent of model proxies.
DIRECT = {"http": "", "https": ""}


def install_signal_handlers():
    def interrupted(*_):
        raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)


def call(cfg, fn, inputs=None):
    response = requests.post(cfg.env_url.rstrip('/') + '/call/go2__' + fn,
                             json={'inputs': inputs or {}}, timeout=cfg.go2_stop_timeout_s, proxies=DIRECT)
    response.raise_for_status()
    return response.json()['outputs']


def require_rgbd(cfg):
    reply = requests.get(cfg.env_url.rstrip('/') + '/health', timeout=10, proxies=DIRECT)
    reply.raise_for_status()
    health = reply.json()
    if not health.get('rgbd_ready'):
        raise RuntimeError('RGB-D must be ready before accepting an instruction: ' + str(health.get('sensor_error')))


async def wait_for_instruction(path):
    while True:
        try:
            return json.loads(path.read_bytes())
        except FileNotFoundError:
            await asyncio.sleep(.25)


def preflight(cfg, *, allow_takeover=False):
    from navgpt.planner.runner import PreflightError, _probe_mcp_tools, expected_tools
    try:
        url = cfg.env_url.rstrip('/') + '/health'
        timeout, deadline = 10, None
        while True:
            response = requests.get(url, timeout=timeout, proxies=DIRECT)
            response.raise_for_status()
            health = response.json()
            if health.get('name') != 'go2' or health.get('platform') != 'go2':
                raise ValueError('service is not Go2')
            if cfg.robot_config_digest and health.get('config_digest') != cfg.robot_config_digest:
                raise ValueError('Go2 hardware configuration mismatch; restart the service with this config')
            unavailable = any(health.get(key) for key in
                              ('locked', 'ended', 'cancelled', 'task_claimed', 'sdk_error', 'takeover_reason'))
            if health.get('rgbd_ready') or unavailable or not health.get(
                    'rgbd_retryable', health.get('sensor_error') == 'RGB-D unavailable or stale'):
                break
            now = time.monotonic()
            if deadline is None:
                deadline = now + health.get('rgbd_wait_timeout_s', 5.0)
            interval = .2
            if deadline - now <= interval:
                break
            time.sleep(interval)
            timeout = max(.001, deadline - time.monotonic())
        if cfg.shard is not None:
            raise ValueError('Go2 cannot run sharded tasks')
        control_key = 'control_ready' if 'control_ready' in health else 'remote_ready'
        paused = (allow_takeover and bool(health.get('takeover_reason'))
                  and not health.get('task_claimed') and not health.get('ended')
                  and not health.get('sdk_error')
                  and health.get('control_error') in (None, health['takeover_reason']))
        errors = {
            'rgbd_ready': health.get('sensor_error'),
            'sdk_ready': health.get('sdk_error') or health.get('sensor_error'),
            control_key: (health.get('control_error') or health.get('takeover_reason')
                          or health.get('sdk_error')
                          or (health.get('remote_error') if health.get('require_remote_feedback', True) else None)),
        }
        for key, reason in errors.items():
            if key == control_key and paused:
                continue
            if not health.get(key):
                if key == 'rgbd_ready' and health.get('rgbd_last_rejection'):
                    rejection = health['rgbd_last_rejection']
                    reason = f'{reason}. {rejection}' if reason else rejection
                detail = f': {reason}' if reason else ''
                raise ValueError(f'Go2 {key} is false{detail}')
        if (health.get('ended') or health.get('task_claimed')
                or ((health.get('locked') or health.get('cancelled')) and not paused)):
            raise ValueError('Go2 service already claimed, cancelled, ended or locked; restart for a new task')
        want = set(expected_tools(cfg.condition))
        if set(health.get('tools', [])) != want:
            raise ValueError('Go2 service tool capabilities mismatch')
        tools = _probe_mcp_tools(cfg)
        if set(tools) != want:
            raise ValueError('Go2 MCP tool capabilities mismatch')
        if cfg.planner_runtime == 'codex':
            from navgpt.planner.runtimes.codex import probe_model
            model = probe_model(cfg)
        elif cfg.planner_runtime == 'openai_compatible':
            from navgpt.planner.runtimes.openai_compatible import probe_model
            model = probe_model(cfg)
        elif cfg.planner_runtime == 'claude':
            from navgpt.planner.runtimes.claude import probe_login, uses_claude_login
            from navgpt.planner.runner import _probe_model
            model = probe_login(cfg.model) if uses_claude_login() else _probe_model(cfg.model)
        else:
            raise ValueError('unknown Planner runtime')
        report = dict(env=health, mcp_tools=tools, model=model, platform='go2')
        if cfg.go2_vla_enabled:
            if not health.get('vla_enabled') or health.get('vla_url') != cfg.vla_url.rstrip('/'):
                raise ValueError('Go2 VLA bridge configuration mismatch')
            reply = requests.get(cfg.vla_url.rstrip('/') + '/info', timeout=10, proxies=DIRECT)
            reply.raise_for_status()
            info = reply.json()
            from navgpt.vla.acceptance import check_info
            check_info(info, cfg.go2_vla_options, cfg.go2_vla_scale)
            report['vla'] = info
        if not health.get('odometry_ready'):
            report['warning'] = 'No continuous odometry: observation works; movement and scans will refuse execution.'
        return report
    except Exception as exc:
        raise PreflightError('Go2 preflight: ' + str(exc)) from exc


async def run(adapter, cfg):
    from navgpt.planner.runner import EpisodeContext, mcp_env_for
    from .evaluation import EvaluationSink
    from navgpt.planner.prompts import go2_briefing
    from navgpt.planner.conversation import ConversationInbox
    from navgpt.planner.turns import PlannerTurnCounter
    from navgpt.planner.go2view import instruction_path, interrupt_path
    waiting = cfg.go2_wait_for_instruction
    submitted = dict(submitted_at=time.time(), submitted_monotonic=time.perf_counter())
    # RGB-D and service readiness are checked before exposing instruction input.
    report = await asyncio.to_thread(preflight, cfg, allow_takeover=True)
    adapter.prepare(cfg)
    task_id = uuid.uuid4().hex
    root = (Path(cfg.output_root) / cfg.resolved_run_name() / task_id).resolve()
    root.mkdir(parents=True)
    meta = dict(
        platform='go2', task_id=task_id, instruction=cfg.robot_instruction,
        model=cfg.model, started_at=time.time(), save_frames=cfg.live)
    if waiting:
        meta['awaiting_instruction'] = True
    atomic_write(root / 'task.json', json.dumps(meta).encode())
    if waiting:
        print(f'Waiting for a browser instruction at run/{cfg.resolved_run_name()}/task/{task_id}', flush=True)
        try:
            submitted = await wait_for_instruction(instruction_path(root, meta))
            cfg = replace(cfg, robot_instruction=submitted['instruction'])
            meta.update(instruction=cfg.robot_instruction, awaiting_instruction=False, started_at=time.time())
            atomic_write(root / 'task.json', json.dumps(meta).encode())
            report = await asyncio.to_thread(preflight, cfg, allow_takeover=True)
            adapter.prepare(cfg)
        except BaseException as exc:
            atomic_write(root / 'result.json', json.dumps(dict(
                platform='go2', task_id=task_id, instruction=cfg.robot_instruction,
                error=type(exc).__name__ + ': ' + str(exc))).encode())
            raise
    meta['initial_instruction'] = cfg.robot_instruction
    atomic_write(root / 'task.json', json.dumps(meta).encode())
    sink = EvaluationSink(root / 'task.jsonl')
    robot_task_id = task_id
    try:
        claimed = await asyncio.to_thread(call, cfg, 'begin_task',
                                          {'task_id': robot_task_id, 'accept_takeover': True})
        if claimed.get('takeover_reason'):
            while True:
                next_id = uuid.uuid4().hex
                try:
                    await asyncio.to_thread(call, cfg, 'resume_task',
                                            {'task_id': robot_task_id, 'new_task_id': next_id})
                except requests.HTTPError as exc:
                    if not waiting or exc.response is None or exc.response.status_code != 503:
                        raise
                    await asyncio.to_thread(require_rgbd, cfg)
                    meta.update(awaiting_instruction=True,
                                instruction_round=meta.get('instruction_round', 0) + 1,
                                takeover_reason=claimed['takeover_reason'],
                                resume_error=exc.response.json().get('error', str(exc)),
                                resume_instruction=cfg.robot_instruction)
                    atomic_write(root / 'task.json', json.dumps(meta).encode())
                    submitted = await wait_for_instruction(instruction_path(root, meta))
                    if submitted.get('finish'):
                        result = dict(platform='go2', task_id=task_id, instruction=cfg.robot_instruction,
                                      status='cancelled', takeover_reason=claimed['takeover_reason'])
                        atomic_write(root / 'result.json', json.dumps(result).encode())
                        sink.close()
                        return result
                    cfg = replace(cfg, robot_instruction=submitted['instruction'])
                else:
                    robot_task_id = next_id
                    meta.update(instruction=cfg.robot_instruction, awaiting_instruction=False,
                                takeover_reason=None, resume_error=None, resume_instruction=None)
                    meta['initial_instruction'] = cfg.robot_instruction
                    atomic_write(root / 'task.json', json.dumps(meta).encode())
                    break
    except BaseException as exc:
        sink.close()
        if waiting:
            atomic_write(root / 'result.json', json.dumps(dict(
                platform='go2', task_id=task_id, instruction=cfg.robot_instruction,
                error=type(exc).__name__ + ': ' + str(exc))).encode())
        raise

    from . import monitor
    capture = monitor.TurnCapture()
    observer = asyncio.create_task(monitor.record(cfg, root, robot_task_id, capture))
    result = {'platform': 'go2', 'task_id': task_id, 'instruction': cfg.robot_instruction,
              'preflight': report}
    phase = meta.get('instruction_round', 0)
    stopped = None

    async def heartbeat(owner):
        while True:
            state = await asyncio.to_thread(call, cfg, 'heartbeat', {'task_id': owner})
            if state.get('cancelled') and not state.get('ended'):
                return state
            await asyncio.sleep(3)

    try:
        while True:
            sink.begin_instruction(phase, cfg.robot_instruction, cfg.planner_runtime, submitted,
                                   model=cfg.model, vla_enabled=cfg.go2_vla_enabled, task_id=task_id,
                                   enabled_tools=list(cfg.tools))
            workdir = root / ('workdir' if phase == 0 else f'workdir-{phase}')
            workdir.mkdir()
            live_dir = root if phase == 0 else root / f'frames-{phase}'
            env = mcp_env_for(cfg, live_dir if cfg.live else None, robot_task_id, cfg.robot_instruction)
            env['NAVGPT_ROBOT_TASK_ID'] = robot_task_id
            env['NAVGPT_GO2_ARCHIVE_DIR'] = str(root)
            # All model backends share the same task and tool briefing.
            ctx = EpisodeContext(go2_briefing(cfg.robot_instruction, vla_enabled=cfg.go2_vla_enabled),
                                 '根据自动提供的最新前向图和位姿开始执行任务。', cfg.model, cfg.max_turns, cfg.max_budget_usd,
                                 dict(cfg.thinking), cfg.effort, list(cfg.betas), env, workdir, cfg.go2_tool_timeout_s)
            ctx.user_messages = ConversationInbox(root, phase, sink, meta)
            meta.update(conversation_enabled=True, awaiting_user=False)
            sink.emit('session_inputs', {'system_prompt': ctx.briefing, 'first_prompt': ctx.first_prompt,
                                         **adapter.describe(ctx)})
            stop_path = interrupt_path(root, phase)
            meta['instruction_running'] = True
            atomic_write(root / 'task.json', json.dumps(meta).encode())
            with sink.instruction_scope():
                planner = asyncio.create_task(adapter.run(ctx, sink))
            worker = asyncio.create_task(heartbeat(robot_task_id))
            interrupt = asyncio.create_task(wait_for_instruction(stop_path))
            planner_error = None
            interrupted = False
            reason = None
            try:
                done, _ = await asyncio.wait((planner, worker, interrupt), timeout=cfg.episode_timeout,
                                             return_when=asyncio.FIRST_COMPLETED)
                reason = None
                interrupted = interrupt in done or stop_path.exists()
                if interrupted:
                    planner.cancel()
                    # Revoke motion before waiting for the Planner's cleanup.
                    stopped = await asyncio.to_thread(call, cfg, 'terminate_episode',
                                                      {'where': 'here', 'task_id': robot_task_id})
                elif not done:
                    planner_error = asyncio.TimeoutError(
                        f'Go2 Planner episode exceeded {cfg.episode_timeout:g}s')
                elif worker in done:
                    state = worker.result()
                    reason = state.get('takeover_reason')
                    if not reason:
                        why = state.get('cancel_reason') or state.get('control_fault')
                        raise RuntimeError(f'Go2 task revoked: {why}' if why else 'Go2 task revoked')
                else:
                    try:
                        result['outcome'] = vars(planner.result())
                    except Exception as exc:
                        planner_error = exc
            finally:
                # Revoke motion for every exit before waiting for provider/MCP cleanup.
                if stopped is None:
                    try:
                        stopped = await asyncio.shield(asyncio.to_thread(
                            call, cfg, 'terminate_episode', {'where': 'here', 'task_id': robot_task_id}))
                    except Exception as exc:
                        stopped = dict(stop_confirmed=False, reason='stop_unconfirmed: ' + str(exc))
                for pending_task in (planner, worker, interrupt):
                    if not pending_task.done() and not pending_task.cancelling():
                        pending_task.cancel()
                drained, pending = await asyncio.wait((planner, worker, interrupt), timeout=5)
                for finished_task in drained:
                    if not finished_task.cancelled():
                        finished_task.exception()
                for pending_task in pending:
                    pending_task.cancel()
                    pending_task.add_done_callback(lambda done: None if done.cancelled() else done.exception())
                if pending:
                    sink.emit('driver_error', {'error': 'Planner cleanup exceeded 5s after motion was revoked'})
                meta.update(instruction_running=False, awaiting_user=False)
                atomic_write(root / 'task.json', json.dumps(meta).encode())
                evaluation_error = planner_error or sys.exc_info()[1]
                sink.finish_instruction(root, result.get('outcome'),
                                        str(evaluation_error) if evaluation_error else
                                        '用户终止指令' if interrupted else reason or stopped.get('takeover_reason'),
                                        stop=stopped)
                # Preserve each instruction's map snapshot and keyframes before
                # rotating ownership, including after manual takeover.
                await monitor.record_once(cfg, root, robot_task_id, capture)

            if not reason:
                reason = stopped.get('takeover_reason')
                if interrupted:
                    text = '当前指令已终止'
                    if not stopped.get('stop_confirmed') and not reason:
                        result['error'] = stopped.get('reason') or '终止后未能确认停稳'
                        text = '已请求终止，未能确认停稳'
                    sink.emit('instruction_interrupted', {'text': text})
                    result.setdefault('instructions', []).append(dict(
                        instruction=cfg.robot_instruction, status='cancelled', stop=stopped))
                if not reason:
                    if planner_error is not None:
                        raise planner_error
                    if (not (waiting or phase or interrupted) or not stopped.get('ready_for_next_instruction')
                            or result.get('error') or result.get('outcome', {}).get('error')):
                        break
                    if not interrupted:
                        result.setdefault('instructions', []).append(dict(
                            instruction=cfg.robot_instruction, outcome=result.get('outcome'), stop=stopped))
            if reason:
                sink.emit('manual_takeover', {'text': reason})
                stopped = None
                result.setdefault('takeovers', []).append(dict(instruction=cfg.robot_instruction, reason=reason))
                result.pop('outcome', None)

            resume_error = None
            resume_instruction = None
            while True:
                phase += 1
                await asyncio.to_thread(require_rgbd, cfg)
                meta.update(awaiting_instruction=True, instruction_round=phase,
                            takeover_reason=reason, resume_error=resume_error,
                            resume_instruction=resume_instruction,
                            previous_instruction_interrupted=interrupted)
                atomic_write(root / 'task.json', json.dumps(meta).encode())
                submitted = await wait_for_instruction(instruction_path(root, meta))
                if submitted.get('finish'):
                    break
                next_id = uuid.uuid4().hex
                try:
                    await asyncio.to_thread(call, cfg, 'resume_task',
                                            {'task_id': robot_task_id, 'new_task_id': next_id})
                except requests.HTTPError as exc:
                    if exc.response is None or exc.response.status_code != 503:
                        raise
                    resume_error = exc.response.json().get('error', str(exc))
                    resume_instruction = submitted['instruction']
                else:
                    robot_task_id = next_id
                    stopped = None
                    break
            if submitted.get('finish'):
                break

            result.pop('outcome', None)
            observer.cancel()
            await asyncio.gather(observer, return_exceptions=True)
            observer = asyncio.create_task(monitor.record(cfg, root, robot_task_id, capture))
            cfg = replace(cfg, robot_instruction=submitted['instruction'])
            sink.planner_turns = PlannerTurnCounter()
            result['instruction'] = cfg.robot_instruction
            meta.update(instruction=cfg.robot_instruction, awaiting_instruction=False,
                        takeover_reason=None, resume_error=None, resume_instruction=None)
            atomic_write(root / 'task.json', json.dumps(meta).encode())
            sink.emit('user_instruction', {'text': cfg.robot_instruction})
    except BaseException as exc:
        result['error'] = type(exc).__name__ + ': ' + str(exc)
        raise
    finally:
        try:
            result['stop'] = stopped or await asyncio.to_thread(call, cfg, 'terminate_episode',
                                                                {'where': 'here', 'task_id': robot_task_id})
        except Exception as exc:
            result['stop'] = dict(stop_confirmed=False, reason='stop_unconfirmed: ' + str(exc))
        sink.finish_instruction(root, result.get('outcome'), result.get('error'), stop=result.get('stop'))
        observer.cancel()
        await asyncio.gather(observer, return_exceptions=True)
        await monitor.record_once(cfg, root, robot_task_id, capture)
        for folder in (root, *root.glob('frames-*')):
            for filename in ('camera.jpg', 'latest.jpg'):
                (folder / filename).unlink(missing_ok=True)
        sink.emit('result', result)
        sink.close()
        atomic_write(root / 'result.json', json.dumps(result, indent=2, default=str).encode())
    print(json.dumps(result, indent=2, default=str))
    return result


def launch(settings, args):
    from navgpt.settings import SettingsError
    from navgpt.cli import _runtime
    cfg = settings.run_config()
    cfg.go2_wait_for_instruction = getattr(args, 'web_instruction', False)
    install_signal_handlers()
    if args.gpus is not None or args.episodes is not None:
        raise SettingsError('Go2 launch runs one task; GPU shards and episode selections are unavailable')
    proc = None
    log = None
    vla_service = None
    try:
        try:
            response = requests.get(cfg.env_url.rstrip('/') + '/health', timeout=2, proxies=DIRECT)
            response.raise_for_status()
            if response.json().get('platform') != 'go2':
                raise SettingsError('robot.url is serving a different platform')
        except requests.ConnectionError:
            python = (settings.paths.get('python') or {}).get('robot', sys.executable)
            directory = Path(cfg.output_root) / '.launch' / cfg.resolved_run_name()
            directory.mkdir(parents=True, exist_ok=True)
            log = (directory / 'robot.log').open('ab')
            cmd = [python, '-m', 'navgpt.robot', '--config', str(settings.source)]
            if args.paths:
                cmd += ['--paths', args.paths]
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + startup_timeout_s(settings.section('robot'))
            while True:
                if proc.poll() is not None:
                    raise SettingsError('Go2 service exited; see ' + str(directory / 'robot.log'))
                try:
                    response = requests.get(cfg.env_url.rstrip('/') + '/health', timeout=1, proxies=DIRECT)
                    if response.ok and response.json().get('rgbd_ready'):
                        break
                except requests.RequestException:
                    pass
                if time.monotonic() > deadline:
                    raise SettingsError('Go2 startup timed out; see ' + str(directory / 'robot.log'))
                time.sleep(.2)
        if cfg.go2_vla_enabled:
            from navgpt.launch import Service, _vla_mismatch
            from urllib.parse import urlsplit
            options = settings.vla_options()
            try:
                reply = requests.get(cfg.vla_url.rstrip('/')+'/info', timeout=2, proxies=DIRECT)
                reply.raise_for_status()
                info = reply.json()
            except requests.ConnectionError:
                if urlsplit(cfg.vla_url).hostname not in ('127.0.0.1', 'localhost', '0.0.0.0', '::1'):
                    raise SettingsError('start the remote VLA service separately before launch')
                if len(settings.gpus) != 1:
                    raise SettingsError('Go2 VLA uses one GPU; GPU sharding is unavailable')
                logs = Path(cfg.output_root)/'.launch'/cfg.resolved_run_name()
                logs.mkdir(parents=True, exist_ok=True)
                vla_service = Service('vla', 0, settings.gpus[0], cfg.vla_url)
                vla_service.start(settings.interpreter('vla'), settings.source, args.paths, logs)
                deadline = time.monotonic()+2400
                while True:
                    if vla_service.proc.poll() is not None:
                        raise SettingsError('VLA service exited; see '+str(vla_service.log))
                    try:
                        reply = requests.get(cfg.vla_url.rstrip('/')+'/info', timeout=2, proxies=DIRECT)
                        reply.raise_for_status()
                        info = reply.json()
                        break
                    except requests.ConnectionError:
                        pass
                    if time.monotonic() > deadline:
                        raise SettingsError('VLA startup timed out; see '+str(vla_service.log))
                    time.sleep(.2)
            why = _vla_mismatch(info, options)
            if why or not info.get('raw_waypoint_prediction'):
                raise SettingsError('VLA service cannot serve Go2: '+(why or '/predict support missing'))
        os.environ.update(settings.provider_env())
        asyncio.run(run(_runtime(cfg), cfg))
        return 0
    finally:
        if proc and not args.keep_services:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        if vla_service and not args.keep_services:
            vla_service.stop()
        if log:
            log.close()
