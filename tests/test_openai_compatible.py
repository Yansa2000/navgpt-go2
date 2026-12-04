"""Provider adaptation tests, including a real stdio MCP round trip."""
import asyncio
import base64
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx
from PIL import Image
from mcp.types import CallToolResult, ImageContent, TextContent

from navgpt.planner.config import RunConfig
from navgpt.planner.runner import EpisodeContext, EventSink, PreflightError
from navgpt.planner.runtimes import openai_compatible as runtime
from navgpt.settings import load


class CompatibleTests(unittest.TestCase):
    def config(self):
        return RunConfig(planner_runtime="openai_compatible", model="qwen3.8-27b", max_budget_usd=None)

    def test_config_and_dispatch(self):
        from navgpt.cli import _runtime
        cfg = load("configs/experiments/vln/scene58_qwen.yaml").run_config()
        self.assertEqual(cfg.model, "qwen3.8-27b")
        self.assertEqual(cfg.base_url, "http://127.0.0.1:8001/v1")
        self.assertIsInstance(_runtime(cfg), runtime.OpenAICompatiblePlannerRuntime)
        runtime.validate_config(cfg)

    def test_local_proxy_bypass_and_remote_auth(self):
        cfg = self.config()
        self.assertFalse(runtime.client_options(cfg)["trust_env"])
        self.assertEqual(runtime.client_options(cfg)['limits'].keepalive_expiry, 2.0)
        cfg.base_url = "https://models.example/v1"
        cfg.api_key_env = "TEST_PLANNER_KEY"
        with patch.dict(os.environ, TEST_PLANNER_KEY="example-secret"):
            opts = runtime.client_options(cfg)
            self.assertTrue(opts["trust_env"])
            self.assertEqual(opts["headers"]["Authorization"], "Bearer example-secret")
        self.assertNotIn("example-secret", str(cfg.to_dict()))

    def test_invalid_config(self):
        cfg = self.config()
        cfg.extra_body = {"messages": []}
        with self.assertRaises(PreflightError):
            runtime.validate_config(cfg)
        cfg.extra_body = {}
        cfg.max_budget_usd = 1
        with self.assertRaises(PreflightError):
            runtime.validate_config(cfg)

    def test_retry_config(self):
        settings = load('configs/experiments/go2.example.yaml')
        settings.data['planner'].update(runtime='openai_compatible', model='test-model',
                                        request_max_retries=3, request_retry_delay_s=1., request_timeout_s=120.)
        cfg = settings.run_config()
        self.assertEqual(cfg.request_max_retries, 3)
        self.assertEqual(cfg.request_retry_delay_s, 1.0)
        self.assertEqual(cfg.request_timeout_s, 120.0)
        for key, value in [('request_max_retries', -1), ('request_retry_delay_s', -1),
                           ('request_retry_delay_s', float('inf'))]:
            with self.subTest(key=key, value=value):
                invalid = self.config()
                setattr(invalid, key, value)
                with self.assertRaises(PreflightError):
                    runtime.validate_config(invalid)

    def test_inventory_probe_and_missing_model(self):
        cfg = self.config()
        client = httpx.Client
        def create_client(**kwargs):
            return client(**kwargs, transport=httpx.MockTransport(lambda request:
                httpx.Response(200, json={"data": [{"id": "qwen3.8-27b"}]})))
        with patch.object(runtime.httpx, "Client", side_effect=create_client):
            self.assertTrue(runtime.probe_model(cfg)["checked"])
            cfg.model = "missing"
            with self.assertRaises(PreflightError):
                runtime.probe_model(cfg)

    def test_wrapped_provider_error_and_cancellation(self):
        from unittest.mock import AsyncMock
        adapter = runtime.OpenAICompatiblePlannerRuntime()
        class Sink:
            class planner_turns:
                count = 2
        with patch.object(adapter, "_run", new=AsyncMock(side_effect=RuntimeError("HTTP 400: context too long"))):
            result = asyncio.run(adapter.run(None, Sink()))
            self.assertEqual(result.error, "HTTP 400: context too long")
            self.assertEqual(result.turns, 2)
        with patch.object(adapter, "_run", new=AsyncMock(side_effect=asyncio.CancelledError())):
            with self.assertRaises(asyncio.CancelledError):
                asyncio.run(adapter.run(None, Sink()))
    def test_image_order_resize_and_history(self):
        buf = io.BytesIO()
        Image.new("RGB", (900, 300), "red").save(buf, format="PNG")
        result = CallToolResult(content=[TextContent(type="text", text="ahead"),
            ImageContent(type="image", mimeType="image/png", data=base64.b64encode(buf.getvalue()).decode())])
        texts, visual = runtime.tool_content(result, 448)
        self.assertEqual(texts, ["ahead"])
        self.assertEqual([b["type"] for b in visual], ["text", "image_url"])
        data = visual[1]["image_url"]["url"].split(",", 1)[1]
        self.assertEqual(Image.open(io.BytesIO(base64.b64decode(data))).width, 448)
        messages = [{"role": "user", "content": visual}]
        runtime.trim_old_images(messages)
        self.assertFalse(any(b["type"] == "image_url" for b in messages[0]["content"]))

    def test_visual_batch_keeps_camera_labels_without_repeating_json(self):
        visual = [{'type': 'text', 'text': '{"status":"succeeded","moves":[]}'},
                  {'type': 'text', 'text': 'front camera'},
                  {'type': 'image_url', 'image_url': {'url': 'front'}},
                  {'type': 'text', 'text': 'right camera'},
                  {'type': 'image_url', 'image_url': {'url': 'right'}}]
        batch = runtime.visual_batch(visual, 'call')
        self.assertEqual([block['type'] for block in batch], ['text', 'image_url', 'text', 'image_url'])
        self.assertIn('front camera', batch[0]['text'])
        self.assertEqual(batch[2]['text'], 'right camera')
        self.assertNotIn('"status"', json.dumps(batch))

    def test_context_rejection_retries_model_without_repeating_actions(self):
        self.test_stdio_mcp_and_http_loop(context_error=True)

    def test_go2_termination_allows_text_summary_without_more_actions(self):
        self.test_stdio_mcp_and_http_loop(go2=True)

    def test_disconnect_retries_inference_without_repeating_robot_actions(self):
        self.test_stdio_mcp_and_http_loop(disconnect=True, go2=True)

    def test_persistent_disconnect_exhausts_retries(self):
        self.test_stdio_mcp_and_http_loop(disconnect=True, persistent_disconnect=True, go2=True)

    def test_read_timeout_reconnects_without_repeating_actions(self):
        self.test_stdio_mcp_and_http_loop(disconnect=True, go2=True, failure='read_timeout')

    def test_total_timeout_reconnects_without_repeating_actions(self):
        self.test_stdio_mcp_and_http_loop(disconnect=True, go2=True, failure='total_timeout')

    def test_persistent_timeout_exhausts_retries(self):
        self.test_stdio_mcp_and_http_loop(disconnect=True, persistent_disconnect=True,
                                        go2=True, failure='read_timeout')

    def test_stdio_mcp_and_http_loop(self, context_error=False, go2=False, disconnect=False,
                                   persistent_disconnect=False, failure='disconnect'):
        import sys
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stub = root / "server.py"
            stub.write_text('''from mcp.server.fastmcp import FastMCP, Image
from PIL import Image as PILImage
import io
m = FastMCP("test")
@m.tool()
def observe_forward():
    b=io.BytesIO(); PILImage.new("RGB",(32,32),"red").save(b,format="PNG")
    return ["ahead", Image(data=b.getvalue(),format="png")]
@m.tool()
def terminate_episode(where: str):
    return {"steps_taken_total": 1, "episode_over": True}
m.run()
''')
            if go2:
                stub.write_text(stub.read_text().replace('{"steps_taken_total": 1, "episode_over": True}',
                                                         '{"ended": True, "stop_confirmed": True, "success": False}'))
            cfg = self.config()
            cfg.live = True
            cfg.request_retry_delay_s = 0
            if failure == 'total_timeout':
                cfg.request_timeout_s = 0.05
            if go2:
                cfg.platform = 'go2'
            ctx = EpisodeContext("Navigate with tools", "Begin", cfg.model, 5, None, {}, None, [], {}, root, 30)
            requests = []
            successes = []
            async def handler(request):
                body = json.loads(request.content)
                requests.append(body)
                if disconnect and (len(requests) == 2 or persistent_disconnect and len(requests) > 2):
                    if failure == 'read_timeout':
                        raise httpx.ReadTimeout('model read timed out', request=request)
                    if failure == 'total_timeout':
                        await asyncio.sleep(1)
                    raise httpx.RemoteProtocolError('Server disconnected without sending a response.', request=request)
                if context_error and len(requests) == 5:
                    return httpx.Response(400, json={"error": {"code": "context_length_exceeded"}})
                successes.append(body)
                if go2 and len(successes) == 3:
                    self.assertEqual(body['tool_choice'], 'none')
                    return httpx.Response(200, json={'choices': [{'message': {'role': 'assistant',
                        'content': 'Stopped; the task was not completed.'}, 'finish_reason': 'stop'}],
                        'usage': {'prompt_tokens': 10, 'completion_tokens': 3}})
                name = "observe_forward" if len(successes) < (5 if context_error else 2) else "terminate_episode"
                args = {} if name == "observe_forward" else {"where": "here"}
                return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "先观察前方，再确认路线。" if len(successes) == 1 else None,
                    "tool_calls": [{"id": str(len(requests)), "type": "function", "function": {
                        "name": name, "arguments": json.dumps(args)}}]}, "finish_reason": "tool_calls"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 3}})
            client = httpx.AsyncClient
            clients = []
            def create_client(**kwargs):
                instance = client(**kwargs, transport=httpx.MockTransport(handler))
                clients.append(instance)
                return instance
            sink = EventSink(root / "episode.jsonl")
            adapter = runtime.OpenAICompatiblePlannerRuntime()
            adapter.prepare(cfg)
            from navgpt.timing import trace_context, collect
            with patch.object(runtime, "mcp_launch", return_value={"command": sys.executable, "args": [str(stub)], "env": {}}), \
                 patch.object(runtime, "expected_tools", return_value=["observe_forward", "terminate_episode"]), \
                 patch.object(runtime.httpx, "AsyncClient", side_effect=create_client), \
                 patch.dict(os.environ, NAVGPT_TIMING_DIR=str(root / "timing")), \
                 trace_context('f' * 32):
                result = asyncio.run(adapter.run(ctx, sink))
                sink.close()
                report = collect('f' * 32, root / 'timing_report.json')
                full = json.loads((root / 'timing_report.json').read_text())
                waits = {s['span_id'] for s in full['spans'] if s['category'] == 'planner.response_wait'}
                for span in full['spans']:
                    if span['category'] == 'planner.request':
                        self.assertIn(span['parent_id'], waits)
            if persistent_disconnect:
                self.assertEqual(result.subtype, 'openai_compatible_error')
                self.assertIn('timed out' if failure == 'read_timeout' else 'Server disconnected', result.error)
                self.assertEqual(len(requests), 4)
                self.assertEqual(sink.tool_calls, {'observe_forward': 1})
                self.assertEqual(requests[1], requests[2])
                self.assertEqual(requests[2], requests[3])
                self.assertEqual(len(clients), 3)
                self.assertTrue(all(c.is_closed for c in clients))
                return
            self.assertEqual(result.subtype, "success")
            self.assertEqual(result.usage["input_tokens"], 50 if context_error else 30 if go2 else 20)
            self.assertEqual(result.turns, 5 if context_error else 3 if go2 else 2)
            self.assertEqual(len(requests), (6 if context_error else 3 if go2 else 2) + int(disconnect))
            self.assertEqual(requests[0]['messages'][0], {'role': 'system', 'content': ctx.briefing})
            if disconnect:
                self.assertEqual(requests[1], requests[2])
                self.assertEqual(len(clients), 2)
                self.assertTrue(all(c.is_closed for c in clients))
            self.assertEqual(requests[1]["messages"][-1]["content"][1]["type"], "image_url")
            self.assertEqual(sink.last_step_result["episode_over"], True)
            self.assertEqual(sink.tool_calls, {"observe_forward": 4 if context_error else 1, "terminate_episode": 1})
            events = [json.loads(line) for line in (root / "episode.jsonl").read_text().splitlines()]
            self.assertTrue(any(e['kind'] == 'assistant_text' and e['text'] == '先观察前方，再确认路线。' for e in events))
            measured = [event for event in events if event['kind'] == 'planner_request']
            self.assertEqual(len(measured), len(requests))  # Includes the rejected request before compaction.
            self.assertTrue(all(event['duration_s'] >= 0 for event in measured))
            inputs = [event for event in events if event['kind'] == 'planner_input']
            self.assertEqual(len(inputs), len(requests))
            self.assertEqual([e['request_id'] for e in inputs], [e['request_id'] for e in measured])
            def restore(value):
                if isinstance(value, dict):
                    return {k: restore(v) for k, v in value.items()}
                if isinstance(value, list):
                    return [restore(v) for v in value]
                if isinstance(value, str) and value.startswith('artifact:'):
                    name = value.split(':', 1)[1]
                    blob = (root / 'planner_inputs' / name).read_bytes()
                    return 'data:image/jpeg;base64,' + base64.b64encode(blob).decode()
                return value
            def redacted(value):
                if isinstance(value, dict): return {k: redacted(v) for k, v in value.items()}
                if isinstance(value, list): return [redacted(v) for v in value]
                if isinstance(value, str) and value.startswith('data:image/'):
                    import hashlib
                    mime, encoded = value.split(',', 1)
                    extension = 'jpg' if 'jpeg' in mime else 'png'
                    return 'artifact-unavailable:' + hashlib.sha256(base64.b64decode(encoded)).hexdigest() + '.' + extension
                return value
            for event, actual in zip(inputs, requests):
                snapshot = json.loads((root / 'planner_inputs' / (event['request_id'] + '.json')).read_text())
                self.assertEqual(snapshot['input'] if go2 else restore(snapshot['input']), redacted(actual) if go2 else actual)
                if go2: self.assertFalse(snapshot['images_saved'])
                self.assertNotIn('Authorization', snapshot['input'])
            responses = [e for e in events if e['kind'] == 'planner_response']
            self.assertEqual(len(responses), len(successes))
            request_ids = {e['request_id'] for e in responses}
            self.assertTrue(all(e['request_id'] in request_ids for e in events if e['kind'] == 'tool_use'))
            tokens = [event['usage'] for event in events if event['kind'] == 'planner_usage']
            self.assertEqual(tokens[-1], result.usage)
            if disconnect:
                self.assertEqual(measured[1]['status_code'], None)
                error_name = {'disconnect': 'RemoteProtocolError', 'read_timeout': 'ReadTimeout',
                              'total_timeout': 'TimeoutError'}[failure]
                self.assertIn(error_name, measured[1]['error'])
                self.assertEqual(inputs[2]['attempt'], 2)
                self.assertEqual(len([e for e in events if e['kind'] == 'planner_retry']), 1)
            if context_error:
                self.assertEqual(measured[4]['status_code'], 400)
                self.assertIn('context_length_exceeded', measured[4]['error'])
                self.assertEqual(inputs[5]['attempt'], 2)
                self.assertLess(len(requests[5]["messages"]), len(requests[4]["messages"]))
                self.assertTrue(any(e["kind"] == "context_compaction" for e in events))


if __name__ == "__main__":
    unittest.main()
