import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, MagicMock, AsyncMock
from types import SimpleNamespace

from navgpt.settings import load, SettingsError
from navgpt.planner.prompts import go2_briefing
from navgpt.planner.runner import expected_tools, _probe_mcp_tools, mcp_env_for, PreflightError
from navgpt.robot import GO2_TOOLS, GO2_TOOL_DESCRIPTIONS, tool_names
from navgpt.robot import task
from tests.go2_vla_fixtures import accepted_info

ROOT = Path(__file__).resolve().parents[1]


class Go2PlannerTests(unittest.TestCase):
    def setUp(self):
        gate = patch.object(task, 'require_rgbd')
        gate.start()
        self.addCleanup(gate.stop)

    def cfg(self):
        return load(ROOT / 'configs/experiments/go2.example.yaml').run_config()

    def test_go2_system_prompt_lists_only_enabled_tools(self):
        import re

        instruction = '沿走廊到远处的门口，再返回。'
        for use_vla in (False, True):
            with self.subTest(vla_enabled=use_vla):
                go2 = go2_briefing(instruction, vla_enabled=use_vla)
                self.assertTrue(go2.startswith('You are controlling a physical Go2 quadruped indoors or on campus grounds.'))
                self.assertEqual(set(re.findall(r'`([a-z_]+)(?:\([^\n]*?\))?`', go2)), set(tool_names(use_vla)))
                self.assertIn('Start with `observe_forward()`', go2)
                self.assertIn('only when available views leave the next route unclear', go2)
                self.assertNotIn('rotation clearance', go2)
                self.assertIn('`navigate_relative(turn_deg, distance_m, lateral_m=0)`', go2)
                self.assertIn('use one move to the next visible stopping point', go2)
                self.assertIn('the opening is beside the robot before making a large turn', go2)
                self.assertIn('left positive, right negative, within the configured limit', go2)
                self.assertIn('Otherwise turn in place, then observe before advancing.', go2)
                self.assertIn('Use the RGB view of the floor to choose a conservative travel distance.', go2)
                self.assertNotIn('depth bands', go2)
                self.assertIn('Decide whether to continue or end from the available evidence.', go2)
                self.assertIn('stop_confirmed=null is normal between moves', go2)
                self.assertIn('`observe_forward(confirm_stop=true)` once', go2)
                self.assertNotIn('Retry the same subgoal', go2)
                self.assertNotIn('end the task with success=false', go2)
                self.assertIn('One lap requires a completed circuit.', go2)
                self.assertIn('brief public progress updates', go2)
                self.assertIn('assistant text alongside tool calls', go2)
                self.assertEqual('Use `navigate_by_instruction()` when the next segment is defined by a visible landmark' in go2, use_vla)
                self.assertEqual('Make the endpoint unambiguous' in go2, use_vla)
                self.assertIn(instruction, go2)
                self.assertNotIn('budget', go2)

    def test_scan_tool_description_preserves_feedback_and_stop_checks(self):
        description = GO2_TOOL_DESCRIPTIONS['scan_surroundings']
        self.assertNotIn('旋转净空', description)
        self.assertIn('反馈须为新鲜数据', description)
        self.assertIn('stop_confirmed', description)

    def test_settings_need_no_simulation_dataset_or_vla(self):
        cfg = self.cfg()
        self.assertEqual(cfg.platform, 'go2')
        self.assertEqual(cfg.verb_prefix, 'go2')
        self.assertEqual(cfg.condition, 'go2_vla')
        self.assertIsNone(cfg.max_turns)
        self.assertIsNone(cfg.episode_timeout)
        self.assertIsNone(cfg.max_budget_usd)
        self.assertEqual(set(cfg.tools), set(tool_names(True)))
        self.assertNotIn("tools", load(ROOT / "configs/experiments/go2.example.yaml").section("planner"))
        self.assertEqual(mcp_env_for(cfg, None)['NAVGPT_CONDITION'], 'go2_vla')

    def test_actual_stdio_surface_lists_only_go2_tools(self):
        tools = _probe_mcp_tools(self.cfg())
        self.assertEqual(set(tools), set(expected_tools('go2_vla')))
        self.assertFalse(set(tools) & {'observe_panorama', 'observe_map', 'navigate_primitive'})
        self.assertNotIn('describe_tool', tools)
        self.assertTrue({'annotate_node','navigate_to_node'} <= set(tools))

    def test_disable_vla_preserves_seven_tool_mode_without_model_dependency(self):
        settings = load(ROOT / 'configs/experiments/go2.example.yaml')
        settings.data['robot']['vla_enabled'] = False
        settings.data['planner']['tools'] = list(GO2_TOOLS)
        cfg = settings.run_config()
        self.assertEqual(cfg.condition,'go2')
        self.assertEqual(set(_probe_mcp_tools(cfg)),set(GO2_TOOLS))
        self.assertFalse(cfg.go2_vla_enabled)

    def test_robot_requests_bypass_model_proxy_settings(self):
        with patch.object(task.requests, 'post') as post:
            post.return_value.json.return_value = {'outputs': {'accepted': True}}
            self.assertTrue(task.call(self.cfg(), 'heartbeat')['accepted'])
            self.assertEqual(post.call_args.kwargs['proxies'], {'http': '', 'https': ''})

    def test_simulation_tools_and_harness_are_rejected(self):
        settings = load(ROOT / 'configs/experiments/go2.example.yaml')
        settings.data['planner']['tools'] = ['observe_forward', 'navigate_by_instruction']
        with self.assertRaises(SettingsError):
            settings.run_config()
        settings.data['planner'].pop('tools')
        settings.data['harness'] = {'interface': 'reference'}
        with self.assertRaises(SettingsError):
            settings.run_config()

    def test_preflight_reads_capabilities_without_motion_or_dataset_calls(self):
        health = dict(name='go2', platform='go2', rgbd_ready=True, sdk_ready=True, remote_ready=True,
                      odometry_ready=False, tools=list(tool_names(True)), config_digest=self.cfg().robot_config_digest,
                      vla_enabled=True, vla_url=self.cfg().vla_url)
        with patch.object(task.requests, 'get') as get, patch.object(task.requests, 'post') as post, \
                patch('navgpt.planner.runner._probe_mcp_tools', return_value=list(tool_names(True))), \
                patch('navgpt.planner.runtimes.codex.probe_model', return_value={'model': 'fake'}):
            get.return_value.json.side_effect = [health, accepted_info(self.cfg().go2_vla_options['model_path']),
                                                dict(health, platform='habitat')]
            report = task.preflight(self.cfg())
            self.assertIn('warning', report)
            post.assert_not_called()
            health['platform'] = 'habitat'
            with self.assertRaises(PreflightError):
                task.preflight(self.cfg())

    def test_preflight_rejects_missing_remote_and_unaccepted_model(self):
        cfg = self.cfg()
        health = dict(name='go2',platform='go2',rgbd_ready=True,sdk_ready=True,remote_ready=True,
                      tools=list(tool_names(True)),config_digest=cfg.robot_config_digest,
                      vla_enabled=True,vla_url=cfg.vla_url)
        with patch.object(task.requests,'get') as get, \
                patch('navgpt.planner.runner._probe_mcp_tools',return_value=list(tool_names(True))), \
                patch('navgpt.planner.runtimes.codex.probe_model',return_value={'model':'fake'}):
            get.return_value.json.return_value = dict(health,remote_ready=False)
            with self.assertRaisesRegex(PreflightError,'remote_ready'):
                task.preflight(cfg)
            info = accepted_info(cfg.go2_vla_options['model_path'])
            info['acceptance'] = None
            get.return_value.json.side_effect = [health,info]
            with self.assertRaisesRegex(PreflightError,'acceptance'):
                task.preflight(cfg)

    def test_preflight_accepts_optional_remote_with_ready_control_backend(self):
        cfg = self.cfg()
        health = dict(name='go2', platform='go2', rgbd_ready=True, sdk_ready=True,
                      remote_ready=False, require_remote_feedback=False, control_ready=True,
                      odometry_ready=True, tools=list(tool_names(True)),
                      config_digest=cfg.robot_config_digest, vla_enabled=True, vla_url=cfg.vla_url)
        with patch.object(task.requests, 'get') as get, \
                patch('navgpt.planner.runner._probe_mcp_tools', return_value=list(tool_names(True))), \
                patch('navgpt.planner.runtimes.codex.probe_model', return_value={'model': 'fake'}):
            get.return_value.json.side_effect = [health, accepted_info(cfg.go2_vla_options['model_path'])]
            self.assertEqual(task.preflight(cfg)['env']['control_ready'], True)

    def test_preflight_reports_control_failure_with_healthy_rgbd_and_sdk(self):
        cfg = self.cfg()
        health = dict(name='go2', platform='go2', rgbd_ready=True, sdk_ready=True,
                      control_ready=False, require_remote_feedback=False, sensor_error=None,
                      config_digest=cfg.robot_config_digest,
                      control_error='SSH onboard control status stale or invalid: age=0.625s, limit=0.5s')
        with patch.object(task.requests, 'get') as get, patch.object(task.requests, 'post') as post:
            get.return_value.json.return_value = health
            with self.assertRaisesRegex(PreflightError, 'control_ready is false: SSH onboard control status stale'):
                task.preflight(cfg)
            post.assert_not_called()

    def test_preflight_waits_for_rgbd_without_claiming_a_task(self):
        cfg = self.cfg()
        health = dict(name='go2', platform='go2', config_digest=cfg.robot_config_digest,
                      rgbd_ready=True, sdk_ready=True, control_ready=True, odometry_ready=True,
                      tools=list(tool_names(True)), vla_enabled=True, vla_url=cfg.vla_url)
        for status in (dict(rgbd_retryable=True, sensor_error='RGB-D awaiting first valid frame'),
                       dict(sensor_error='RGB-D unavailable or stale')):
            with self.subTest(status=status), patch.object(task.requests, 'get') as get, \
                    patch.object(task.requests, 'post') as post, patch.object(task.time, 'sleep') as sleep, \
                    patch('navgpt.planner.runner._probe_mcp_tools', return_value=list(tool_names(True))), \
                    patch('navgpt.planner.runtimes.codex.probe_model', return_value={'model': 'fake'}):
                get.return_value.json.side_effect = [
                    dict(health, rgbd_ready=False, **status), health,
                    accepted_info(cfg.go2_vla_options['model_path']),
                ]
                self.assertTrue(task.preflight(cfg)['env']['rgbd_ready'])
                sleep.assert_called_once_with(.2)
                post.assert_not_called()

    def test_preflight_reports_rgbd_rejection_at_deadline_and_fails_fast_on_clock_fault(self):
        cfg = self.cfg()
        health = dict(name='go2', platform='go2', config_digest=cfg.robot_config_digest,
                      rgbd_ready=False, rgbd_retryable=True, sensor_error='RGB-D awaiting first valid frame',
                      rgbd_wait_timeout_s=30.,
                      rgbd_last_rejection='discarded SSH RGB-D frame 42: color age 3.500s')
        with patch.object(task.requests, 'get') as get, patch.object(task.time, 'sleep') as sleep, \
                patch.object(task.time, 'monotonic', side_effect=[10., 10.2, 20., 20.2, 39.9]):
            get.return_value.json.return_value = health
            with self.assertRaisesRegex(PreflightError, 'discarded SSH RGB-D frame 42'):
                task.preflight(cfg)
            self.assertEqual(get.call_count, 3)
            self.assertEqual(sleep.call_count, 2)
        clock_fault = 'SSH clock synchronization failed'
        with patch.object(task.requests, 'get') as get, patch.object(task.time, 'sleep') as sleep:
            get.return_value.json.return_value = dict(health, sdk_error=clock_fault,
                                                      sensor_error=clock_fault, rgbd_last_rejection=None)
            with self.assertRaisesRegex(PreflightError, clock_fault):
                task.preflight(cfg)
            get.assert_called_once()
            sleep.assert_not_called()

    def test_startup_preflight_allows_only_unclaimed_manual_takeover(self):
        cfg = self.cfg()
        reason = 'manual takeover: wireless controller input'
        health = dict(name='go2', platform='go2', rgbd_ready=True, sdk_ready=True,
                      control_ready=False, control_error=reason, takeover_reason=reason,
                      locked=True, cancelled=True, tools=list(tool_names(True)),
                      config_digest=cfg.robot_config_digest, vla_enabled=True, vla_url=cfg.vla_url)
        with patch.object(task.requests, 'get') as get, \
                patch('navgpt.planner.runner._probe_mcp_tools', return_value=list(tool_names(True))), \
                patch('navgpt.planner.runtimes.codex.probe_model', return_value={'model': 'fake'}):
            get.return_value.json.side_effect = [health, accepted_info(cfg.go2_vla_options['model_path'])]
            self.assertEqual(task.preflight(cfg, allow_takeover=True)['env'], health)
            for change in ({}, {'task_claimed': True}, {'ended': True},
                           {'sdk_error': 'clock fault'}, {'control_error': 'control stale'},
                           {'rgbd_ready': False, 'sensor_error': 'camera fault'}, {'sdk_ready': False}):
                get.return_value.json.side_effect = None
                get.return_value.json.return_value = dict(health, **change)
                with self.subTest(change=change), self.assertRaises(PreflightError):
                    task.preflight(cfg, allow_takeover=bool(change))

    def test_startup_takeover_waits_for_handback_before_starting_planner(self):
        from navgpt.planner.go2view import submit_instruction
        cfg = self.cfg()
        cfg.go2_wait_for_instruction = True
        adapter = MagicMock()
        adapter.describe.return_value = {}
        adapter.run = AsyncMock(return_value=SimpleNamespace(error=None))
        calls = []
        reason = 'manual takeover: wireless controller input'

        def call(cfg, fn, inputs=None):
            calls.append((fn, inputs))
            if fn == 'begin_task':
                return dict(accepted=True, takeover_reason=reason)
            if fn == 'resume_task' and sum(f == fn for f, _ in calls) == 1:
                response = SimpleNamespace(status_code=503, json=lambda: {'error': 'remote is active'})
                raise task.requests.HTTPError(response=response)
            return dict(stop_confirmed=True)

        async def exercise(root, finish):
            pending = asyncio.create_task(task.run(adapter, cfg))

            async def wait_round(number):
                for _ in range(200):
                    path = next(root.rglob('task.json'), None)
                    if path:
                        meta = json.loads(path.read_text())
                        if meta.get('awaiting_instruction') and meta.get('instruction_round', 0) == number:
                            return path, meta
                    await asyncio.sleep(.01)
                self.fail('startup did not accept instruction')

            path, _ = await wait_round(0)
            submit_instruction(path.parent, '去门口')
            path, meta = await wait_round(1)
            self.assertFalse(pending.done())
            adapter.run.assert_not_called()
            self.assertEqual(meta['resume_error'], 'remote is active')
            self.assertFalse((path.parent / 'result.json').exists())
            submit_instruction(path.parent, None if finish else '去窗边', round_number=1, finish=finish)
            return await asyncio.wait_for(pending, 3)

        for finish in (False, True):
            with self.subTest(finish=finish), tempfile.TemporaryDirectory() as directory:
                cfg.output_root = directory
                calls.clear()
                adapter.reset_mock()
                with patch.object(task, 'preflight', return_value={}), \
                        patch.object(task, 'call', side_effect=call), \
                        patch('navgpt.robot.monitor.record_once', new_callable=AsyncMock):
                    result = asyncio.run(exercise(Path(directory), finish))
                if finish:
                    adapter.run.assert_not_called()
                    self.assertEqual(result['status'], 'cancelled')
                else:
                    self.assertIn('去窗边', adapter.run.call_args.args[0].briefing)
                    owner = adapter.run.call_args.args[0].mcp_env['NAVGPT_ROBOT_TASK_ID']
                    self.assertNotEqual(owner, calls[0][1]['task_id'])
                    self.assertEqual(result['instruction'], '去窗边')

    def test_manual_takeover_keeps_window_open_until_new_instruction(self):
        from navgpt.planner.go2view import submit_instruction

        contexts = []

        class Adapter:
            def prepare(self,cfg): pass
            def describe(self,ctx): return {}
            async def run(self,ctx,sink):
                contexts.append(ctx)
                if len(contexts) == 1:
                    await asyncio.Event().wait()
                return SimpleNamespace(error=None)

        calls = []
        def call(cfg,fn,inputs=None):
            calls.append((fn, inputs))
            if fn == 'heartbeat' and not any(name == 'resume_task' for name, _ in calls):
                return dict(cancelled=True, takeover_reason='manual takeover: test')
            if fn == 'resume_task' and sum(name == 'resume_task' for name, _ in calls) == 1:
                response = SimpleNamespace(status_code=503, json=lambda: {'error': 'remote is active'})
                raise task.requests.HTTPError(response=response)
            return dict(stop_confirmed=True)

        async def exercise(cfg):
            pending = asyncio.create_task(task.run(Adapter(), cfg))
            for _ in range(100):
                meta = next(Path(cfg.output_root).rglob('task.json'), None)
                if meta and json.loads(meta.read_text()).get('takeover_reason'):
                    break
                await asyncio.sleep(.01)
            else:
                self.fail('the task did not enter manual takeover')
            self.assertFalse(pending.done())
            self.assertFalse((meta.parent / 'result.json').exists())
            self.assertIn('terminate_episode', [fn for fn, _ in calls])
            with self.assertRaises(FileExistsError):
                submit_instruction(meta.parent, '旧页面提交')
            submit_instruction(meta.parent, '从当前位置前进', round_number=1)
            for _ in range(100):
                state = json.loads(meta.read_text())
                if state['instruction_round'] == 2:
                    break
                await asyncio.sleep(.01)
            else:
                self.fail('the rejected handback did not allow a retry')
            self.assertEqual(state['resume_error'], 'remote is active')
            self.assertFalse(pending.done())
            submit_instruction(meta.parent, state['resume_instruction'], round_number=2)
            return await asyncio.wait_for(pending, timeout=3)

        cfg = self.cfg()
        with tempfile.TemporaryDirectory() as directory:
            cfg.output_root = directory
            with patch.object(task,'preflight',return_value={}),patch.object(task,'call',side_effect=call), \
                 patch('navgpt.robot.monitor.record_once',new_callable=AsyncMock):
                result = asyncio.run(exercise(cfg))
            self.assertEqual(len(list(Path(directory).rglob('task.json'))), 1)
            self.assertIn('manual takeover', result['takeovers'][0]['reason'])
            self.assertTrue(result['stop']['stop_confirmed'])
            self.assertIn('从当前位置前进', contexts[1].briefing)
            self.assertNotEqual(contexts[0].mcp_env['NAVGPT_ROBOT_TASK_ID'],
                                contexts[1].mcp_env['NAVGPT_ROBOT_TASK_ID'])

    def test_driver_reports_the_robot_cancellation_reason(self):
        adapter = MagicMock()
        adapter.describe.return_value = {}

        async def run(ctx, sink):
            await asyncio.Event().wait()

        adapter.run = run

        def call(cfg, fn, inputs=None):
            if fn == 'heartbeat':
                return dict(cancelled=True, ended=False, cancel_reason='cancel_motion requested')
            return dict(stop_confirmed=True)

        with tempfile.TemporaryDirectory() as directory:
            cfg = self.cfg()
            cfg.output_root = directory
            with patch.object(task, 'preflight', return_value={}), \
                    patch.object(task, 'call', side_effect=call), \
                    patch('navgpt.robot.monitor.record_once', new_callable=AsyncMock):
                with self.assertRaisesRegex(RuntimeError, 'Go2 task revoked: cancel_motion requested'):
                    asyncio.run(task.run(adapter, cfg))
            result = json.loads(next(Path(directory).rglob('result.json')).read_text())
            self.assertTrue(result['stop']['stop_confirmed'])
            self.assertIn('cancel_motion requested', result['error'])

    def test_browser_sends_multiple_instructions_and_finishes_one_window(self):
        from navgpt.planner.go2view import submit_instruction

        cfg = self.cfg()
        cfg.go2_wait_for_instruction = True
        adapter = MagicMock()
        adapter.describe.return_value = {}
        adapter.run = AsyncMock(return_value=SimpleNamespace(error=None))

        async def exercise(root, preflight, call):
            pending = asyncio.create_task(task.run(adapter, cfg))

            async def wait_for_round(round_number):
                for _ in range(150):
                    meta = next(root.rglob('task.json'), None)
                    if meta:
                        state = json.loads(meta.read_text())
                        if state['awaiting_instruction'] and state.get('instruction_round', 0) == round_number:
                            return meta.parent
                    await asyncio.sleep(.01)
                self.fail(f'window did not accept instruction round {round_number}')

            directory = await wait_for_round(0)
            preflight.assert_called_once()
            call.assert_not_called()
            submit_instruction(directory, '去门口后停下')
            self.assertEqual(await wait_for_round(1), directory)
            self.assertFalse((directory / 'result.json').exists())
            submit_instruction(directory, '向左转后停下', round_number=1)
            self.assertEqual(await wait_for_round(2), directory)
            submit_instruction(directory, None, round_number=2, finish=True)
            result = await asyncio.wait_for(pending, timeout=3)
            self.assertEqual(result['instruction'], '向左转后停下')
            self.assertEqual([item['instruction'] for item in result['instructions']],
                             ['去门口后停下', '向左转后停下'])
            self.assertEqual(call.call_args_list[0].args[1], 'begin_task')
            first, second = [item.args[0] for item in adapter.run.await_args_list]
            self.assertIn('去门口后停下', first.briefing)
            self.assertIn('向左转后停下', second.briefing)
            self.assertNotEqual(first.mcp_env['NAVGPT_ROBOT_TASK_ID'], second.mcp_env['NAVGPT_ROBOT_TASK_ID'])

        with tempfile.TemporaryDirectory() as directory:
            cfg.output_root = directory
            with patch.object(task, 'preflight', return_value={}) as preflight, \
                    patch.object(task, 'call', return_value={'ready_for_next_instruction': True}) as call, \
                    patch('navgpt.robot.monitor.record_once', new_callable=AsyncMock):
                asyncio.run(exercise(Path(directory), preflight, call))

    def test_running_user_messages_do_not_restart_or_revoke_task(self):
        from navgpt.planner.conversation import submit_message
        from navgpt.planner.runner import SessionOutcome
        contexts = []
        rpcs = []
        class Adapter:
            def prepare(self, cfg): pass
            def describe(self, ctx): return {}
            async def run(self, ctx, sink):
                contexts.append(ctx)
                sink.emit('assistant_text', {'text': '你说的是左边的门吗？'})
                message = await ctx.user_messages.receive(waiting=True)
                ctx.user_messages.acknowledge(message)
                sink.emit('assistant_text', {'text': '收到，前往左边的门。'})
                return SessionOutcome()
        def call(cfg, fn, inputs=None):
            rpcs.append(fn)
            return dict(stop_confirmed=True)
        async def exercise(cfg):
            pending = asyncio.create_task(task.run(Adapter(), cfg))
            for _ in range(200):
                paths = list(Path(cfg.output_root).rglob('task.json'))
                if paths and json.loads(paths[0].read_text()).get('awaiting_user'):
                    path = paths[0]
                    break
                await asyncio.sleep(.01)
            else:
                self.fail('Planner did not wait for a reply')
            self.assertNotIn('terminate_episode', rpcs)
            self.assertNotIn('resume_task', rpcs)
            submit_message(path.parent, '是的，左边的门', 0)
            result = await asyncio.wait_for(pending, 3)
            self.assertNotIn('error', result)
            self.assertEqual(len(contexts), 1)
            self.assertEqual(rpcs.count('begin_task'), 1)
            self.assertEqual(rpcs.count('terminate_episode'), 1)
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(task, 'preflight', return_value={}), \
                patch.object(task, 'call', side_effect=call), \
                patch('navgpt.robot.monitor.record_once', new_callable=AsyncMock), \
                patch('builtins.print'):
            cfg = self.cfg()
            cfg.output_root = directory
            asyncio.run(exercise(cfg))

    def test_browser_interrupt_stops_robot_before_planner_cleanup_and_waits_for_confirmation(self):
        from navgpt.planner.go2view import request_interrupt, submit_instruction

        async def exercise(cfg, confirmed):
            cleanup = asyncio.Event()
            exit_cleanup = asyncio.Event()
            adapter = MagicMock()
            adapter.describe.return_value = {}

            async def run(ctx, sink):
                try:
                    await asyncio.Event().wait()
                finally:
                    cleanup.set()
                    await exit_cleanup.wait()

            adapter.run = run
            stopped = dict(ended=confirmed, stop_confirmed=confirmed,
                           ready_for_next_instruction=confirmed, reason=None if confirmed else 'stop_unconfirmed')

            def call(cfg, fn, inputs=None):
                return stopped if fn == 'terminate_episode' else {}

            async def wait_for(predicate):
                for _ in range(200):
                    if predicate():
                        return
                    await asyncio.sleep(.01)
                self.fail('instruction state did not change')

            with patch.object(task, 'call', side_effect=call) as rpc:
                pending = asyncio.create_task(task.run(adapter, cfg))
                meta = None

                def is_running():
                    nonlocal meta
                    meta = next(Path(cfg.output_root).rglob('task.json'), None)
                    return meta and json.loads(meta.read_text()).get('instruction_running')

                await wait_for(is_running)
                request_interrupt(meta.parent, 0)
                try:
                    await wait_for(lambda: any(c.args[1] == 'terminate_episode' for c in rpc.call_args_list))
                    self.assertTrue(cleanup.is_set())
                    self.assertFalse(pending.done())
                finally:
                    exit_cleanup.set()
                if confirmed:
                    await wait_for(lambda: json.loads(meta.read_text()).get('awaiting_instruction'))
                    self.assertFalse((meta.parent / 'result.json').exists())
                    submit_instruction(meta.parent, None, round_number=1, finish=True)
                result = await asyncio.wait_for(pending, timeout=3)
                self.assertEqual(result['instructions'][0]['status'], 'cancelled')
                self.assertEqual(result['stop']['stop_confirmed'], confirmed)
                self.assertEqual(result.get('error'), None if confirmed else 'stop_unconfirmed')

        for confirmed in (True, False):
            with self.subTest(stop_confirmed=confirmed), tempfile.TemporaryDirectory() as directory:
                cfg = self.cfg()
                cfg.output_root = directory
                with patch.object(task, 'preflight', return_value={}), \
                        patch('navgpt.robot.monitor.record_once', new_callable=AsyncMock):
                    asyncio.run(exercise(cfg, confirmed))

    def test_launch_starts_one_vla_service_and_cleans_it_up(self):
        settings = load(ROOT / 'configs/experiments/go2.example.yaml')
        settings.paths['checkpoints'] = {'navgpt3-4b':'/models/NavGPT3-4B'}
        args = SimpleNamespace(gpus=None,episodes=None,paths=None,keep_services=False)
        robot_response, vla_response = MagicMock(), MagicMock()
        robot_response.json.return_value = {'platform':'go2'}
        vla_response.json.return_value = {'model_version':'NavGPT3-4B','view_num':1,
                                          'raw_waypoint_prediction':True}
        with tempfile.TemporaryDirectory() as directory:
            settings.data['output']['dir'] = directory
            with patch.object(task.requests,'get',side_effect=[robot_response, task.requests.ConnectionError(), vla_response]), \
                    patch('navgpt.launch.Service') as service, \
                    patch.object(type(settings),'interpreter',return_value='/env/vla/python'), \
                    patch.object(task,'install_signal_handlers'), \
                    patch('navgpt.cli._runtime'), patch.object(task,'run',new_callable=AsyncMock) as run:
                service.return_value.proc.poll.return_value = None
                self.assertEqual(task.launch(settings,args),0)
                self.assertEqual(service.call_count,1)
                self.assertEqual(service.call_args.args[:3],('vla',0,0))
                service.return_value.start.assert_called_once()
                service.return_value.stop.assert_called_once()
                run.assert_awaited_once()

    def test_driver_stops_on_provider_failure_and_saves_result_without_scoring(self):
        class Adapter:
            def prepare(self, cfg):
                pass
            def describe(self, ctx):
                return {}
            async def run(self, ctx, sink):
                self.ctx = ctx
                raise RuntimeError('provider disconnected')
        cfg = self.cfg()
        calls = []
        def call(config, fn, inputs=None):
            calls.append((fn, inputs))
            return dict(ended=fn == 'terminate_episode', stop_confirmed=True)
        with tempfile.TemporaryDirectory() as directory:
            cfg.output_root = directory
            with patch.object(task, 'preflight', return_value={}), patch.object(task, 'call', side_effect=call), \
                 patch('navgpt.robot.monitor.record_once',new_callable=AsyncMock):
                with self.assertRaisesRegex(RuntimeError, 'provider disconnected'):
                    asyncio.run(task.run(Adapter(), cfg))
            result_path, = Path(directory).rglob('result.json')
            result = json.loads(result_path.read_text())
            self.assertTrue(result['stop']['stop_confirmed'])
            self.assertNotIn('aggregate', result)
            self.assertEqual(calls[0][0], 'begin_task')
            self.assertIn('terminate_episode', [name for name, _ in calls])
            self.assertFalse({'reset', 'evaluate', 'teleport'} & {name for name, _ in calls})

    def test_driver_without_episode_deadline_preserves_tool_timeout(self):
        from navgpt.planner.runner import SessionOutcome

        class Adapter:
            def prepare(self, cfg):
                pass

            def describe(self, ctx):
                return {}

            async def run(self, ctx, sink):
                self.tool_timeout = ctx.timeout
                await asyncio.sleep(0)
                return SessionOutcome(subtype='success')

        cfg = self.cfg()
        adapter = Adapter()
        with tempfile.TemporaryDirectory() as directory:
            cfg.output_root = directory
            with patch.object(task, 'preflight', return_value={}), \
                    patch.object(task, 'call', return_value={'stop_confirmed': True}) as call, \
                    patch('navgpt.robot.monitor.record_once', new_callable=AsyncMock):
                result = asyncio.run(task.run(adapter, cfg))
        self.assertEqual(adapter.tool_timeout, cfg.go2_tool_timeout_s)
        self.assertEqual(result['outcome']['subtype'], 'success')
        self.assertEqual(call.call_args.args[1], 'terminate_episode')

    def test_driver_reports_episode_deadline_and_preserves_provider_timeout(self):
        class Adapter:
            def prepare(self, cfg):
                pass

            def describe(self, ctx):
                return {}

            async def run(self, ctx, sink):
                if provider_timeout:
                    raise asyncio.TimeoutError('provider timeout')
                await asyncio.Event().wait()

        for provider_timeout, reason in ((False, 'Go2 Planner episode exceeded 0.05s'),
                                         (True, 'provider timeout')):
            with self.subTest(provider_timeout=provider_timeout), tempfile.TemporaryDirectory() as directory:
                cfg = self.cfg()
                cfg.output_root = directory
                cfg.episode_timeout = .05
                with patch.object(task, 'preflight', return_value={}), \
                        patch.object(task, 'call', return_value={'stop_confirmed': True}) as call, \
                        patch('navgpt.robot.monitor.record_once', new_callable=AsyncMock):
                    with self.assertRaisesRegex(asyncio.TimeoutError, reason):
                        asyncio.run(task.run(Adapter(), cfg))
                self.assertEqual(call.call_args.args[1], 'terminate_episode')
                result = json.loads(next(Path(directory).rglob('result.json')).read_text())
                self.assertIn(reason, result['error'])
                self.assertTrue(result['stop']['stop_confirmed'])


if __name__ == '__main__':
    unittest.main()


class Go2ToolConcurrencyTests(unittest.IsolatedAsyncioTestCase):
    def test_scan_bearings_use_recorded_final_heading(self):
        import math
        from navgpt.planner.tools.go2_tools import _scan_frame

        # Recorded scan from dd20c4a5: the fourth view is right, not left.
        final = dict(yaw=-0.807231068611145, frame_id='odom')
        yaws = (-0.7216283355176184, 0.7436755785471539,
                2.3429975465815636, -2.342148619141584)
        frames = [_scan_frame(dict(paired_pose=dict(yaw=yaw, frame_id='odom')), i, final)
                  for i, yaw in enumerate(yaws, 1)]
        self.assertEqual([f['direction'] for f in frames], ['front', 'left', 'back', 'right'])
        self.assertEqual([f['turn_deg'] for f in frames], [4.9, 88.86, -179.51, -87.94])
        self.assertIn('第4张图', frames[3]['label'])
        self.assertIn('turn_deg=-87.94', frames[3]['label'])

        # Partial scan did not restore its heading: use the actual final yaw.
        final['yaw'] = math.radians(170)
        view = dict(paired_pose=dict(yaw=math.radians(-170), frame_id='odom'))
        self.assertEqual(_scan_frame(view, 1, final)['turn_deg'], 20)
        final['yaw'] = math.radians(-170)
        view['paired_pose']['yaw'] = math.radians(170)
        self.assertEqual(_scan_frame(view, 1, final)['turn_deg'], -20)

    def test_scan_bearings_do_not_guess_without_compatible_poses(self):
        from navgpt.planner.tools.go2_tools import _scan_frame

        final = dict(yaw=0, frame_id='odom')
        for view, end in (
            ({}, final),
            (dict(paired_pose=final), None),
            (dict(paired_pose=dict(yaw=0, frame_id='other')), final),
            (dict(paired_pose=dict(frame_id='odom')), final),
            (dict(paired_pose=dict(yaw=float('nan'), frame_id='odom')), final),
            (dict(pose_context=final, pose_context_fresh=False), final),
        ):
            with self.subTest(view=view, end=end):
                result = _scan_frame(view, 4, end)
                self.assertIsNone(result['turn_deg'])
                self.assertEqual(result['direction'], 'unknown')
                self.assertIn('bearing_error', result)
        result = _scan_frame(dict(pose_context=final, pose_context_fresh=True), 1, final)
        self.assertEqual(result['turn_deg'], 0)

    async def test_scan_navigation_and_stop_review_payloads(self):
        import base64
        from io import BytesIO
        from PIL import Image
        from navgpt.planner.tools.go2_tools import register

        tools, calls = {}, []

        class Registry:
            def tool(self, **kwargs):
                def register_tool(function):
                    tools[function.__name__] = function
                    return function
                return register_tool

        png = BytesIO()
        Image.new('RGB', (16, 16)).save(png, format='PNG')
        rgb = base64.b64encode(png.getvalue()).decode()
        pose = dict(x=0, y=0, yaw=0, frame_id='odom', received=10, clock_error_s=.01)
        trace = [dict(pose, x=x, received=i) for i, x in enumerate((0, .01, .1, .11))]
        sample = dict(rgb=rgb, paired_pose=pose, places=[{'id': 0}])
        responses = {
            'go2__scan_surroundings': dict(status='succeeded', final_pose=pose, moves=[{}],
                                           trajectory=trace, frames=[sample] * 4),
            'go2__navigate_to_node': dict(status='succeeded', arrived=True, final_pose=pose, moves=[{}],
                                          trajectory=trace, observation=sample),
            'go2__navigate_relative': dict(status='partial', reason='goal not reached', final_pose=pose,
                                          stop_command_sent=True, stop_confirmed=None, actual_distance_m=.11,
                                          moves=[{'turn_diagnostics': {'feedback_age_s': .02}}],
                                          trajectory=trace, observation=sample),
            'go2__observe_forward': dict(rgb=rgb, pose=pose, trajectory=[[0, 0], [1, 0]]),
            'go2__terminate_episode': dict(ended=True, stop_confirmed=True, success=False),
        }

        def call(name, inputs):
            calls.append((name, inputs))
            return responses[name]

        register(Registry(), call, lambda name: None, lambda data, name: None)
        with patch.object(asyncio, 'to_thread', new_callable=AsyncMock,
                          side_effect=lambda function, *args: function(*args)), \
                patch.dict('os.environ', NAVGPT_INSTRUCTION='巡逻一圈'):
            scan, *images = await tools['scan_surroundings']()
            scan = json.loads(scan)
            self.assertNotIn('moves', scan)
            self.assertNotIn('trajectory', scan)
            self.assertEqual(len(images), 8)
            for index, metadata in enumerate(scan['frames'], 1):
                self.assertEqual(metadata['pose'], dict(x=0, y=0, yaw=0, frame_id='odom'))
                self.assertEqual(metadata['view_index'], index)
                self.assertEqual(metadata['direction'], 'front')
                self.assertEqual(metadata['turn_deg'], 0)
                self.assertEqual(images[(index - 1) * 2], metadata['label'])
                self.assertEqual(images[(index - 1) * 2 + 1].to_image_content().mimeType, 'image/jpeg')

            route, = await tools['navigate_to_node'](0)
            route = json.loads(route)
            self.assertTrue(route['arrived'])
            self.assertNotIn('moves', route)
            self.assertEqual(route['trajectory'], [[0, 0], [.1, 0], [.11, 0]])

            review, image = await tools['observe_forward'](confirm_stop=True)
            review = json.loads(review)
            self.assertEqual(set(review), {'instruction', 'pose', 'trajectory'})
            self.assertEqual(review['instruction'], '巡逻一圈')
            self.assertEqual(image.to_image_content().mimeType, 'image/png')
            result, = await tools['terminate_episode'](success=False)
            self.assertFalse(json.loads(result)['success'])

            relative, image = await tools['navigate_relative'](turn_deg=0, distance_m=.2)
            relative = json.loads(relative)
            original = responses['go2__navigate_relative']
            self.assertEqual(relative, {
                **{key: original[key] for key in ('status', 'reason', 'final_pose', 'stop_command_sent',
                                                   'stop_confirmed', 'actual_distance_m')},
                'move_count': 1,
                'trajectory': [[0, 0], [.1, 0], [.11, 0]],
                'observation': {'paired_pose': pose, 'places': [{'id': 0}]},
            })
            self.assertEqual(image.to_image_content().mimeType, 'image/png')
            self.assertIn('turn_diagnostics', original['moves'][0])
            self.assertEqual(original['trajectory'], trace)

            clearance = dict(status='unknown', reason='missing depth', distance_m=.5)
            responses['go2__observe_forward'] = dict(rgb=rgb,
                                                      forward_clearance=clearance)
            observation, _ = await tools['observe_forward'](clearance_distance_m=.5)
            self.assertEqual(json.loads(observation), {'forward_clearance': clearance})
        self.assertEqual(calls[0][1].keys(), {'task_id'})
        self.assertTrue(calls[2][1]['confirm_stop'])
        self.assertFalse(calls[3][1]['success'])
        self.assertEqual(calls[-1][1]['clearance_distance_m'], .5)

    async def test_cancel_reaches_robot_while_motion_request_is_pending(self):
        import threading
        from mcp.server.fastmcp.tools.base import Tool
        from navgpt.planner.tools.go2_tools import register

        tools = {}
        started = threading.Event()
        released = threading.Event()
        completed = threading.Event()
        cancel_saw_pending = []

        class Registry:
            def tool(self, **kwargs):
                def decorate(function):
                    tools[function.__name__] = Tool.from_function(function)
                    return function
                return decorate

        def call(name, inputs):
            if name == 'go2__navigate_relative':
                started.set()
                released.wait(.5)
                completed.set()
                return {'status': 'cancelled'}
            cancel_saw_pending.append(not completed.is_set())
            released.set()
            return {'status': 'cancelled', 'stop_confirmed': True}

        register(Registry(), call, lambda name: None, lambda data, name: None)
        motion = asyncio.create_task(tools['navigate_relative'].run(
            {'turn_deg': 0, 'distance_m': .7}))
        try:
            await asyncio.sleep(.02)
            self.assertTrue(started.is_set())
            await tools['cancel_motion'].run({})
            await motion
            self.assertEqual(cancel_saw_pending, [True])
        finally:
            released.set()
            await motion
