"""Instruction-level accounting, independent verification, and report durability."""
import asyncio
import contextvars
import itertools
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from navgpt.robot import evaluation, task
from navgpt.planner import go2view
from navgpt.settings import load


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.now = 0.
        clock = patch.object(evaluation.time, 'perf_counter', side_effect=lambda: self.now)
        clock.start()
        self.addCleanup(clock.stop)

    def sink(self, runtime='openai_compatible', round_number=0):
        sink = evaluation.EvaluationSink(self.root / 'task.jsonl')
        self.addCleanup(sink.close)
        sink.begin_instruction(round_number, '绕货架巡逻并返回', runtime,
                               dict(submitted_at=100, submitted_monotonic=0), model='test', vla_enabled=True)
        return sink

    def emit(self, sink, at, kind, **payload):
        self.now = at
        sink.emit(kind, payload)

    def stop(self, sink, success=True, server_success=True, stopped=True):
        self.emit(sink, 12, 'tool_use', id='stop', name='mcp__env__terminate_episode',
                  input=dict(where='here', success=success))
        self.emit(sink, 13, 'tool_result', tool_use_id='stop', texts=[json.dumps(dict(
            ended=True, stop_confirmed=stopped, success=server_success))])

    def test_timings_counts_failures_tokens_and_success_boundary(self):
        sink = self.sink()
        self.emit(sink, 1, 'system_init')
        self.emit(sink, 4, 'planner_request', duration_s=3)
        self.emit(sink, 4, 'planner_usage', usage=dict(input_tokens=10, output_tokens=5,
                                                     cache_read_input_tokens=2, cache_creation_input_tokens=1))
        self.emit(sink, 4, 'tool_use', id='vla', name='mcp__env__navigate_by_instruction', input={})
        self.emit(sink, 10, 'tool_result', tool_use_id='vla', texts=[json.dumps(dict(
            status='partial', no_progress_count=2, vla_request_count=3,
            vla_inference_times_s=[1, 2, 3], vla_model_times_s=[.1, .2, .3]))])
        self.emit(sink, 11, 'planner_request', duration_s=1)
        self.stop(sink)
        self.emit(sink, 20, 'assistant_text', text='任务完成。')
        self.now = 21
        record = sink.finish_instruction(self.root)
        self.assertTrue(record['planner_ended'])
        self.assertTrue(record['planner_success'])
        self.assertEqual(record['completion_time_s'], 13)  # Excludes final answer and verification.
        self.assertEqual(record['execution_time_s'], 21)
        self.assertEqual(record['planner_requests']['timing'], dict(count=2, mean_s=2, min_s=1, max_s=3))
        self.assertEqual(record['tool_calls_total'], 2)
        self.assertEqual(record['tools']['navigate_by_instruction']['failures'], 1)
        self.assertEqual(record['tools']['navigate_by_instruction']['timing']['mean_s'], 6)
        self.assertEqual(record['tools']['terminate_episode']['timing']['mean_s'], 1)
        self.assertEqual(record['no_progress_count'], 2)
        self.assertEqual(record['vla_inference']['mean_s'], 2)
        self.assertEqual(record['planner_tokens']['total_tokens'], 18)
        self.assertNotIn('success', record)  # No final success before user verification.

    def test_only_explicit_accepted_planner_success_grants_completion_time(self):
        for verdict, server, stopped in [(None, True, True), (False, False, True), (True, False, True), (True, True, False)]:
            with self.subTest(verdict=verdict, server=server, stopped=stopped):
                sink = self.sink()
                self.stop(sink, verdict, server, stopped)
                record = sink.finish_instruction(self.root)
                self.assertIsNot(record['planner_success'], True)
                self.assertIsNone(record['completion_time_s'])

    def test_missing_measurements_and_unreturned_tools_are_not_zero_latency(self):
        sink = self.sink()
        self.emit(sink, 1, 'tool_use', id='lost', name='observe_forward', input={})
        self.now = 5
        record = sink.finish_instruction(self.root, error='timeout', stop=dict(task_no_progress_count=2))
        self.assertEqual(record['tools']['observe_forward']['failures'], 1)
        self.assertEqual(record['tools']['observe_forward']['incomplete'], 1)
        self.assertIsNone(record['tools']['observe_forward']['timing']['mean_s'])
        self.assertIsNone(record['vla_inference']['mean_s'])
        self.assertIsNone(record['planner_tokens']['total_tokens'])
        self.assertIsNone(record['completion_time_s'])
        self.assertEqual(record['no_progress_count'], 2)  # Includes a cancelled tool's undelivered feedback.

    def test_durable_evidence_separates_session_execution_and_task_result(self):
        sink = self.sink()
        self.emit(sink, 1, 'session_inputs', system_prompt='planner prompt', first_prompt='observe')
        self.emit(sink, 2, 'planner_input', request_id='a' * 32, attempt=1, images_saved=True)
        self.emit(sink, 3, 'planner_response', request_id='a' * 32, message=dict(content='先观察'))
        self.emit(sink, 4, 'tool_use', id='move', name='navigate_to_node', input=dict(target=0), request_id='a' * 32)
        feedback = json.dumps(dict(status='partial', arrived=False, reason='path deviation'))
        self.emit(sink, 5, 'tool_result', tool_use_id='move', texts=[feedback])
        self.stop(sink, success=False, server_success=False)
        record = sink.finish_instruction(self.root, dict(subtype='success', error=None))
        saved = json.loads((self.root / 'evaluation-0.json').read_text())
        self.assertEqual(saved, record)
        self.assertEqual(saved['session']['status'], 'normal_end')
        self.assertIs(saved['planner_success'], False)
        move, stop = saved['tool_call_evidence']
        self.assertEqual(move['transport_status'], 'returned')
        self.assertEqual(move['execution_status'], 'partial')
        self.assertEqual(move['input'], dict(target=0))
        self.assertEqual(move['returned_texts'], [feedback])
        self.assertEqual(move['request_id'], 'a' * 32)
        self.assertEqual(stop['execution_status'], 'succeeded')
        self.assertEqual(saved['planner_evidence']['requests'][0]['file'], 'planner_inputs/' + 'a' * 32 + '.json')
        self.assertEqual(saved['planner_evidence']['responses'][0]['message']['content'], '先观察')
        self.assertNotIn('success', saved)  # User verification remains separate.

    def test_execution_evidence_does_not_invent_success(self):
        from navgpt.planner.request_trace import execution_status
        for feedback, expected in [(dict(status='partial'), 'partial'),
                                   (dict(status='succeeded', arrived=False), 'partial'),
                                   (dict(status='succeeded', stop_confirmed=False), 'failed'),
                                   (dict(status='succeeded', stop_confirmed=None), 'succeeded'),
                                   (dict(observation_id=1), 'unknown')]:
            with self.subTest(feedback=feedback):
                self.assertEqual(execution_status([feedback]), expected)

    def test_sdk_window_excludes_tools_and_final_cleanup_and_marks_source(self):
        sink = self.sink(runtime='codex')
        self.emit(sink, 1, 'system_init')
        self.emit(sink, 2, 'assistant_text', text='先观察')
        self.emit(sink, 4, 'tool_use', id='a', name='observe_forward', input={})
        self.emit(sink, 8, 'tool_result', tool_use_id='a', texts=['{}'])
        self.emit(sink, 11, 'assistant_text', text='没有完成任务')
        self.now = 20
        record = sink.finish_instruction(self.root, dict(usage=dict(input_tokens=5, output_tokens=2)))
        self.assertEqual(record['planner_requests']['count'], 2)
        self.assertEqual(record['planner_requests']['source'], 'sdk_response_window')
        self.assertEqual(record['planner_requests']['timing']['mean_s'], 3)
        self.assertEqual(record['planner_tokens']['total_tokens'], 7)
        self.assertEqual(record['planner_evidence']['input_capture'], 'sdk_internal_unavailable')

    def test_each_instruction_has_its_own_metrics(self):
        sink = self.sink()
        self.stop(sink)
        with sink.instruction_scope():
            old_context = contextvars.copy_context()
        sink.finish_instruction(self.root)
        sink.begin_instruction(1, '去门口', 'openai_compatible')
        self.assertIsNone(sink.last_step_result)
        old_context.run(sink.emit, 'tool_use', dict(id='late', name='observe_forward', input={}))
        self.emit(sink, 15, 'planner_request', duration_s=2)
        self.now = 16
        second = sink.finish_instruction(self.root, error='aborted')
        self.assertEqual(second['tool_calls_total'], 0)
        self.assertEqual(second['planner_requests']['count'], 1)
        self.assertFalse(second['planner_ended'])
        self.assertIsNone(second['planner_success'])
        self.assertTrue((self.root / 'evaluation-0.json').exists())
        self.assertTrue((self.root / 'evaluation-1.json').exists())


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def seed(self, ended=True, planner=True, round_number=0):
        record = evaluation.InstructionEvaluation(round_number, '<script>alert(1)</script>',
                                                  'openai_compatible', time.time(), time.perf_counter(), {}).finish()
        record.update(planner_ended=ended, planner_success=planner)
        (self.root / f'evaluation-{round_number}.json').write_text(json.dumps(record))

    def wait_for_report(self, round_number=0):
        path = self.root / f'report-{round_number}.json'
        deadline = time.monotonic() + 3
        while not path.exists():
            self.assertLess(time.monotonic(), deadline, 'background report did not complete')
            time.sleep(.01)
        return json.loads(path.read_text())

    def test_all_three_conditions_are_required_and_reports_escape_instruction(self):
        for round_number, (ended, planner, user) in enumerate(itertools.product((False, True), repeat=3)):
            self.seed(ended, planner, round_number)
            evaluation.submit_verification(self.root, round_number, user)
            report = self.wait_for_report(round_number)
            self.assertEqual(report['success'], ended and planner and user)
            content = (self.root / f'report-{round_number}.html').read_text()
            self.assertNotIn('<script>alert(1)</script>', content)
            self.assertIn('&lt;script&gt;', content)

    def test_validation_idempotence_and_async_generation(self):
        for number, value in [(0, True), (-1, True), (True, True), (0, 'true')]:
            with self.assertRaises((ValueError, FileExistsError)):
                evaluation.submit_verification(self.root, number, value)
        self.seed()
        entered, release = threading.Event(), threading.Event()
        original = evaluation.render_report
        def blocked_report(record):
            entered.set()
            release.wait(3)
            return original(record)
        with patch.object(evaluation, 'render_report', side_effect=blocked_report) as renderer:
            try:
                evaluation.submit_verification(self.root, 0, True)
                self.assertTrue(entered.wait(1))
                self.assertFalse((self.root / 'report-0.json').exists())
                evaluation.submit_verification(self.root, 0, True)
                self.assertEqual(renderer.call_count, 1)
                with self.assertRaises(FileExistsError):
                    evaluation.submit_verification(self.root, 0, False)
            finally:
                release.set()
            self.assertTrue(self.wait_for_report()['success'])

    def test_report_job_recovers_from_restart_and_can_retry_errors(self):
        self.seed()
        (self.root / 'verification-0.json').write_text(json.dumps(dict(success=False)))
        self.assertEqual(evaluation.evaluations(self.root)[0]['report_status'], 'pending')
        self.assertFalse(self.wait_for_report()['success'])
        self.seed(round_number=1)
        with patch.object(evaluation, 'render_report', side_effect=RuntimeError('disk check')):
            evaluation.submit_verification(self.root, 1, True)
            deadline = time.monotonic() + 3
            while not (self.root / 'report-error-1.json').exists():
                self.assertLess(time.monotonic(), deadline)
                time.sleep(.01)
        self.assertEqual(evaluation.evaluations(self.root)[1]['report_status'], 'error')
        evaluation.submit_verification(self.root, 1, True)
        self.assertTrue(self.wait_for_report(1)['success'])

    def test_real_task_lifecycle_saves_planner_judgment_before_verification(self):
        cfg = load('configs/experiments/go2.example.yaml').run_config()
        cfg.output_root = str(self.root)
        cfg.go2_wait_for_instruction = False
        adapter = MagicMock()
        adapter.describe.return_value = {}
        async def run(ctx, sink):
            sink.emit('tool_use', dict(id='stop', name='terminate_episode', input=dict(success=True)))
            sink.emit('tool_result', dict(tool_use_id='stop', texts=[json.dumps(dict(
                ended=True, stop_confirmed=True, success=True))]))
            return SimpleNamespace(error=None, usage=dict(input_tokens=20, output_tokens=5))
        adapter.run = run
        with patch.object(task, 'preflight', return_value={}), \
                patch.object(task, 'call', return_value=dict(ended=True, stop_confirmed=True)), \
                patch('navgpt.robot.monitor.record', new=AsyncMock()), \
                patch('navgpt.robot.monitor.record_once', new=AsyncMock()), patch('builtins.print'):
            asyncio.run(task.run(adapter, cfg))
        directory = next(self.root.glob('*/*/evaluation-0.json')).parent
        snapshot = json.loads((directory / 'evaluation-0.json').read_text())
        self.assertTrue(snapshot['planner_success'])
        self.assertFalse((directory / 'report-0.json').exists())
        evaluation.submit_verification(directory, 0, True)
        self.root = directory
        self.assertTrue(self.wait_for_report()['success'])


class SDKUsageTests(unittest.TestCase):
    def test_claude_repeated_message_usage_is_replaced_before_final_result(self):
        from claude_agent_sdk import AssistantMessage, TextBlock
        from navgpt.planner.runtimes.claude import ClaudePlannerRuntime
        from navgpt.planner.runner import EpisodeContext

        class Client:
            def __init__(self, **kwargs):
                pass
            async def __aenter__(self):
                return self
            async def __aexit__(self, *args):
                pass
            async def get_mcp_status(self):
                return dict(mcpServers=[dict(name='env', status='connected')])
            async def query(self, prompt):
                pass
            async def receive_response(self):
                for identity, inputs, outputs in [('one', 10, 1), ('one', 10, 3), ('two', 20, 2)]:
                    yield AssistantMessage(content=[TextBlock(text='观察中')], model='test', message_id=identity,
                                           usage=dict(input_tokens=inputs, output_tokens=outputs))

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sink = evaluation.EvaluationSink(root / 'task.jsonl')
            sink.begin_instruction(0, '观察', 'claude')
            ctx = EpisodeContext('Observe', 'Begin', 'test', None, None, {}, None, [], {}, root, 30)
            runtime = ClaudePlannerRuntime()
            try:
                with patch('claude_agent_sdk.ClaudeSDKClient', Client), patch.object(runtime, '_options', return_value=None):
                    outcome = asyncio.run(runtime.run(ctx, sink))
                record = sink.finish_instruction(root, vars(outcome))
            finally:
                sink.close()
            self.assertEqual(record['planner_tokens']['input_tokens'], 30)
            self.assertEqual(record['planner_tokens']['output_tokens'], 5)
            self.assertEqual(record['planner_tokens']['total_tokens'], 35)
