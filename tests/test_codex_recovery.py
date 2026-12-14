"""Codex silence detection and same-thread recovery without robot command replay."""
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from navgpt.planner.config import RunConfig
from navgpt.planner.runner import EpisodeContext, expected_tools, PreflightError
from navgpt.planner.runtimes.codex import CodexPlannerRuntime, validate_config
from navgpt.planner.runtimes.codex_watchdog import CodexWatchdog, CodexIdleTimeout


def event(method, **payload):
    return SimpleNamespace(method=method, payload=SimpleNamespace(params=payload))


class Sink:
    def __init__(self):
        self.events = []
        self.last_step_result = None
        self.planner_turns = SimpleNamespace(count=0)

    def emit(self, name, payload):
        self.events.append((name, payload))

    def mark_first_stream_delta(self, _):
        pass


class Turn:
    id = 'old-turn'

    def __init__(self, *, metadata=False, acknowledge=True):
        self.interrupted = asyncio.Event()
        self.metadata = metadata
        self.acknowledge = acknowledge
        self.closed = False

    async def interrupt(self):
        if self.acknowledge:
            self.interrupted.set()

    async def stream(self):
        try:
            while not self.interrupted.is_set():
                if self.metadata:
                    yield event('thread/tokenUsage/updated', tokenUsage={'total': {}})
                await asyncio.sleep(.002)
            yield event('turn/completed', turn={'status': 'interrupted'})
        finally:
            self.closed = True


class WatchdogTests(unittest.IsolatedAsyncioTestCase):
    async def test_metadata_does_not_prevent_timeout_and_interrupt_is_drained(self):
        turn, sink = Turn(metadata=True), Sink()
        watch = CodexWatchdog(.02, .2)
        seen = []
        with self.assertRaises(CodexIdleTimeout):
            async for item in watch.events(turn, sink):
                seen.append(item.method)
        self.assertIn('turn/completed', seen)
        self.assertTrue(turn.closed)
        self.assertEqual(sink.events[0][0], 'codex_idle_timeout')

    async def test_unconfirmed_interrupt_aborts_and_cleans_reader(self):
        turn = Turn(acknowledge=False)
        watch = CodexWatchdog(.01, .2, interrupt_timeout=.02)
        with self.assertRaisesRegex(RuntimeError, 'not confirmed'):
            async for _ in watch.events(turn, Sink()):
                pass
        self.assertTrue(turn.closed)

    async def test_tool_sleep_compaction_have_bounded_separate_waits(self):
        for kind in ['mcpToolCall', 'sleep', 'contextCompaction']:
            with self.subTest(kind=kind):
                class WorkingTurn(Turn):
                    async def stream(self):
                        yield event('item/started', item={'id': 'work', 'type': kind, 'durationMs': 30})
                        await asyncio.sleep(.03)
                        yield event('item/completed', item={'id': 'work', 'type': kind})
                        yield event('turn/completed', turn={'status': 'completed'})
                sink = Sink()
                async for _ in CodexWatchdog(.01, .1).events(WorkingTurn(), sink):
                    pass
                self.assertFalse(sink.events)

    async def test_effective_deltas_refresh_clock(self):
        class StreamingTurn(Turn):
            async def stream(self):
                for _ in range(5):
                    await asyncio.sleep(.01)
                    yield event('item/agentMessage/delta', delta='text')
                yield event('turn/completed', turn={'status': 'completed'})
        async for _ in CodexWatchdog(.03, .1).events(StreamingTurn(), Sink()):
            pass

    def test_delivered_results_remain_available_for_recovery_with_bounded_history(self):
        from navgpt.planner.motion_status import MotionStatusStream
        stream = MotionStatusStream(None, Sink())
        for identity in range(10):
            frame = dict(rgb='cG5n', actions=[{'action_id': identity, 'status': 'succeeded'}])
            stream.accept(frame)
            stream.mark_delivered(frame)
        self.assertFalse(stream.pending_results)
        self.assertFalse(stream.completed_results)
        self.assertEqual(list(stream.recent_results), list(range(2, 10)))

    async def test_async_motion_has_its_own_bound_then_idle_window(self):
        motion = SimpleNamespace(active=True)
        class MotionTurn(Turn):
            async def stream(self):
                await asyncio.sleep(.04)
                motion.active = False
                await asyncio.sleep(.005)
                yield event('item/completed', item={'type': 'agentMessage', 'text': '继续'})
                yield event('turn/completed', turn={'status': 'completed'})
        sink = Sink()
        async for _ in CodexWatchdog(.015, .2, motion_stream=motion).events(MotionTurn(), sink):
            pass
        self.assertFalse(sink.events)

    async def test_cancellation_closes_reader(self):
        turn = Turn()
        async def consume():
            async for _ in CodexWatchdog(10, 10).events(turn, Sink()):
                pass
        task = asyncio.create_task(consume())
        await asyncio.sleep(.01)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(turn.closed)


class RecoveryTests(unittest.IsolatedAsyncioTestCase):
    async def exercise(self, *, recover=True, active=False, stop_confirmed=True, tool_evidence=False, unknown_tool=False):
        prompts, starts, sink = [], [], Sink()
        cfg = RunConfig(codex_idle_timeout_s=.015, codex_recovery_max_retries=5,
                        codex_recovery_retry_delay_s=0, max_budget_usd=None)
        class SuccessfulTurn(Turn):
            async def stream(self):
                sink.last_step_result = {'ended': True}
                yield event('item/completed', item={'type': 'agentMessage', 'text': '完成'})
                yield event('turn/completed', turn={'status': 'completed'})
        class InitialTurn(Turn):
            async def stream(self):
                if tool_evidence or unknown_tool:
                    item = {'id': 'move-once', 'type': 'mcpToolCall', 'tool': 'navigate_relative',
                            'arguments': {'distance_m': .7}}
                    yield event('item/started', item=item)
                    if not unknown_tool:
                        yield event('item/completed', item=dict(item, result={'content': [
                            {'type': 'text', 'text': '{"status":"running","action_id":5}'}]}))
                async for item in super().stream():
                    yield item
        class Thread:
            id = 'original-thread'
            async def turn(self, prompt, **kwargs):
                prompts.append(prompt)
                return SuccessfulTurn() if recover and len(prompts) > 1 else InitialTurn(metadata=True)
        class Client:
            def __init__(self, *args):
                self._client = SimpleNamespace(request=AsyncMock(return_value=SimpleNamespace(
                    data=[SimpleNamespace(name='env', tools={n: {} for n in expected_tools('go2')})])))
            async def __aenter__(self): return self
            async def __aexit__(self, *args): pass
            async def thread_start(self, **kwargs):
                starts.append(kwargs)
                return Thread()
        frame = dict(rgb='cG5n', actions=[], motion_active=active, pose={})
        if tool_evidence:
            frame['actions'] = [{'action_id': 5, 'status': 'succeeded', 'tool': 'navigate_relative',
                                 'result': {'actual_distance_m': .5134}}]
        async def stop(*_):
            if not stop_confirmed:
                raise RuntimeError('stop unconfirmed')
            return {'stop_confirmed': True}
        with TemporaryDirectory() as folder:
            ctx = EpisodeContext('system', '原始目标', 'test', None, None, {}, None, [],
                                 {'NAVGPT_CONDITION': 'go2', 'NAVGPT_GO2_ASYNC_ACTIONS': '1',
                                  'NAVGPT_GO2_STATUS_POLL_INTERVAL_S': '.01'}, Path(folder), .1)
            runtime = CodexPlannerRuntime()
            runtime.cfg = cfg
            with patch('openai_codex.AsyncCodex', Client), \
                 patch('navgpt.planner.runtimes.codex.runtime_config', return_value={'features': {}}), \
                 patch('navgpt.planner.motion_status._capture', return_value=frame), \
                 patch('navgpt.planner.motion_status._observation', return_value=frame), \
                 patch('navgpt.planner.motion_status.confirm_wait_stop', side_effect=stop) as stopper:
                result = await asyncio.wait_for(runtime.run(ctx, sink), 2)
                return result, prompts, starts, sink, stopper.await_count

    async def test_recovers_on_same_thread_with_event_image_without_tool_replay(self):
        result, prompts, starts, sink, stops = await self.exercise()
        self.assertIsNone(result.error)
        self.assertEqual(len(starts), 1)
        self.assertEqual(len(prompts), 2)
        self.assertIn('不得重放', prompts[1][0].text)
        self.assertEqual(len(prompts[1]),2)
        self.assertNotIn('base64',prompts[1][0].text)
        self.assertEqual(stops, 1)
        self.assertFalse(any(k == 'tool_use' for k, _ in sink.events))

    async def test_exactly_five_retries_then_explicit_error(self):
        result, prompts, starts, sink, stops = await self.exercise(recover=False)
        self.assertEqual(len(prompts), 6)
        self.assertEqual(len(starts), 1)
        self.assertEqual(stops, 5)
        self.assertEqual(result.subtype, 'codex_idle_timeout')
        self.assertIn('exhausted', result.error)
        self.assertEqual(len([e for e in sink.events if e[0] == 'codex_recovery']), 5)

    async def test_active_robot_prevents_automatic_recovery(self):
        result, prompts, _, _, stops = await self.exercise(active=True)
        self.assertEqual(len(prompts), 1)
        self.assertIn('robot is active', result.error)
        self.assertEqual(stops, 0)

    async def test_completed_motion_evidence_survives_one_time_delivery(self):
        result, prompts, _, sink, _ = await self.exercise(tool_evidence=True)
        self.assertIsNone(result.error)
        self.assertIn('0.5134', prompts[1][0].text)
        self.assertEqual(len([k for k, _ in sink.events if k == 'tool_use']), 1)

    async def test_unknown_tool_outcome_prevents_retry(self):
        result, prompts, _, _, stops = await self.exercise(unknown_tool=True)
        self.assertEqual(len(prompts), 1)
        self.assertIn('tool outcome unknown', result.error)
        self.assertEqual(stops, 0)

    def test_settings_parse_limits_and_reject_invalid_values(self):
        from navgpt.settings import Settings, SettingsError
        def parse(**limits):
            return Settings(Path('test.yaml'), {'planner': {'runtime': 'codex', **limits}}, {}).run_config()
        cfg = parse(codex_idle_timeout_s=20, codex_recovery_max_retries=5)
        self.assertEqual((cfg.codex_idle_timeout_s, cfg.codex_recovery_max_retries), (20, 5))
        for limits in [dict(codex_idle_timeout_s=float('inf')), dict(codex_idle_timeout_s=True),
                       dict(codex_recovery_max_retries=1.5), dict(codex_recovery_retry_delay_s=-1)]:
            with self.assertRaises(SettingsError):
                parse(**limits)

    async def test_stop_failure_prevents_new_turn(self):
        with self.assertRaisesRegex(RuntimeError, 'stop unconfirmed'):
            await self.exercise(stop_confirmed=False)

    def test_defaults_and_invalid_limits(self):
        cfg = RunConfig(max_budget_usd=None)
        self.assertEqual((cfg.codex_idle_timeout_s, cfg.codex_recovery_max_retries), (20, 5))
        for key, value in [('codex_idle_timeout_s', 0), ('codex_idle_timeout_s', float('nan')),
                           ('codex_recovery_max_retries', -1), ('codex_recovery_max_retries', True)]:
            bad = RunConfig(max_budget_usd=None)
            setattr(bad, key, value)
            with self.assertRaises(PreflightError):
                validate_config(bad)
