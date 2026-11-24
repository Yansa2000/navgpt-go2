import asyncio
import contextvars
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
from navgpt.timing import Span, collect, current, headers, timed, trace_context, requests


class TimingTests(unittest.TestCase):
    def test_nested_self_time_and_http_residual(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, NAVGPT_TIMING_DIR=directory):
            trace = 'a' * 32
            with trace_context(trace):
                with Span('episode', 'root'):
                    with Span('http.vla', 'client'):
                        with Span('vla.server', 'server'):
                            time.sleep(.002)
                        time.sleep(.002)
            report = collect(trace, Path(directory) / 'summary.json')
            self.assertEqual(len(report['categories']), 3)
            self.assertGreater(report['communication_and_client_residual_s']['http.vla'], 0)
            self.assertLess(report['categories']['episode']['self_s'], report['categories']['episode']['total_s'])
            self.assertIsNone(current())

    def test_invalid_header_and_request_propagation(self):
        with trace_context('../../bad'):
            self.assertFalse(headers())
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, NAVGPT_TIMING_DIR=directory):
            import requests as original
            with trace_context('b' * 32), patch.object(original, 'post') as post:
                post.return_value.status_code = 200
                requests.post('http://localhost:8000/act', json={'secret_image': 'not recorded'})
                h = post.call_args.kwargs['headers']
                self.assertEqual(h['X-NavGPT-Trace-Id'], 'b' * 32)
                self.assertEqual(len(h['X-NavGPT-Parent-Span-Id']), 32)
            text = ''.join(p.read_text() for p in Path(directory).glob('*.jsonl'))
            self.assertNotIn('secret_image', text)

    def test_async_error_records_and_restores_context(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, NAVGPT_TIMING_DIR=directory):
            @timed('planner.request')
            async def fail():
                raise RuntimeError('test')
            with trace_context('c' * 32):
                with self.assertRaises(RuntimeError): asyncio.run(fail())
            row = json.loads(next(Path(directory).glob('*.jsonl')).read_text())
            self.assertTrue(row['error'])
            self.assertEqual(row['trace_id'], 'c' * 32)

    def test_event_sink_response_wait(self):
        from navgpt.planner.runner import EventSink
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, NAVGPT_TIMING_DIR=directory):
            with trace_context('d' * 32):
                sink = EventSink(Path(directory) / 'episode.jsonl')
                sink.emit('system_init', {})
                sink.emit('assistant_text', {'text': 'Begin'})
                sink.emit('tool_use', {'id': '1', 'name': 'tool', 'input': {}})
                sink.emit('tool_result', {'tool_use_id': '1', 'texts': []})
                sink.emit('result', {})
                sink.close()
            report = collect('d' * 32, Path(directory) / 'report.json')
            self.assertEqual(report['categories']['planner.response_wait']['count'], 2)

    def test_episode_automatically_writes_report(self):
        from unittest.mock import AsyncMock
        from navgpt.planner.runner import run_episode
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, NAVGPT_TIMING_DIR=directory):
            root = Path(directory) / 'run'
            with patch('navgpt.planner.runner._run_episode', new=AsyncMock(return_value={'status': 'completed'})):
                record = asyncio.run(run_episode(None, None, 0, root))
            self.assertEqual(len(record['trace_id']), 32)
            self.assertGreaterEqual(record['finished_at_unix'], record['started_at_unix'])
            self.assertTrue((root / 'timing/episode_0.json').is_file())
            self.assertTrue((root / 'timing/episode_0.csv').is_file())
            self.assertIn('episode', record['timing']['categories'])


if __name__ == '__main__': unittest.main()
