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

    def test_context_rejection_retries_model_without_repeating_actions(self):
        self.test_stdio_mcp_and_http_loop(context_error=True)

    def test_stdio_mcp_and_http_loop(self, context_error=False):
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
            cfg = self.config()
            ctx = EpisodeContext("Navigate with tools", "Begin", cfg.model, 5, None, {}, None, [], {}, root, 30)
            requests = []
            successes = []
            def handler(request):
                body = json.loads(request.content)
                requests.append(body)
                if context_error and len(requests) == 5:
                    return httpx.Response(400, json={"error": {"code": "context_length_exceeded"}})
                successes.append(body)
                name = "observe_forward" if len(successes) < (5 if context_error else 2) else "terminate_episode"
                args = {} if name == "observe_forward" else {"where": "here"}
                return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": None,
                    "tool_calls": [{"id": str(len(requests)), "type": "function", "function": {
                        "name": name, "arguments": json.dumps(args)}}]}, "finish_reason": "tool_calls"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 3}})
            client = httpx.AsyncClient
            def create_client(**kwargs):
                return client(**kwargs, transport=httpx.MockTransport(handler))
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
            self.assertEqual(result.subtype, "success")
            self.assertEqual(result.usage["input_tokens"], 50 if context_error else 20)
            self.assertEqual(result.turns, 5 if context_error else 2)
            self.assertEqual(len(requests), 6 if context_error else 2)
            self.assertEqual(requests[1]["messages"][-1]["content"][1]["type"], "image_url")
            self.assertEqual(sink.last_step_result["episode_over"], True)
            self.assertEqual(sink.tool_calls, {"observe_forward": 4 if context_error else 1, "terminate_episode": 1})
            if context_error:
                self.assertLess(len(requests[5]["messages"]), len(requests[4]["messages"]))
                events = [json.loads(line) for line in (root / "episode.jsonl").read_text().splitlines()]
                self.assertTrue(any(e["kind"] == "context_compaction" for e in events))


if __name__ == "__main__":
    unittest.main()
