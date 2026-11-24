"""Chat Completions planner with the existing stdio MCP navigation server.

No provider SDK or Codex login is required. Images follow tool results as user
content, since many compatible servers accept only text in tool messages.
"""
from __future__ import annotations

import base64
import io
import json
import os
import math
from datetime import timedelta
from urllib.parse import urlsplit

import httpx
from PIL import Image
from navgpt.timing import Span, headers, timed

from ..runner import PreflightError, SessionOutcome, expected_tools, mcp_launch
from ..turns import TURN_UNIT
from .context import NavigationContext, context_length_error


def validate_config(cfg):
    url = urlsplit(cfg.base_url)
    if url.scheme not in ("http", "https") or not url.hostname or url.username or url.password:
        raise PreflightError("planner.base_url must be an HTTP(S) URL without credentials")
    if cfg.max_budget_usd is not None:
        raise PreflightError("openai_compatible cannot enforce USD budgets; set max_budget_usd: null")
    if min(cfg.max_tokens, cfg.image_max_edge, cfg.max_turns, cfg.request_timeout_s) <= 0:
        raise PreflightError("Planner token, image, turn and timeout limits must be positive")
    if min(cfg.context_budget_tokens, cfg.context_recent_turns) <= 0 or cfg.context_memory_chars < 1024:
        raise PreflightError("Context budget/recent turns must be positive; memory must be >= 1024 chars")
    if cfg.temperature < 0:
        raise PreflightError("planner.temperature must be nonnegative")
    if not math.isfinite(cfg.temperature) or not math.isfinite(cfg.request_timeout_s):
        raise PreflightError("Planner temperature and timeout must be finite")
    if cfg.api_key_env and not os.environ.get(cfg.api_key_env):
        raise PreflightError("Missing API key environment variable: " + cfg.api_key_env)
    reserved = {"messages", "model", "tools", "tool_choice", "stream", "parallel_tool_calls",
                "max_tokens", "temperature"}
    if reserved & cfg.extra_body.keys():
        raise PreflightError("planner.extra_body cannot override " + str(sorted(reserved & cfg.extra_body.keys())))


def client_options(cfg):
    # Local model traffic must not be sent through the terminal's external proxy.
    local = urlsplit(cfg.base_url).hostname in ("127.0.0.1", "localhost", "::1")
    headers = {}
    if cfg.api_key_env:
        headers["Authorization"] = "Bearer " + os.environ[cfg.api_key_env]
    return dict(base_url=cfg.base_url.rstrip("/") + "/", headers=headers,
                timeout=cfg.request_timeout_s, trust_env=not local)


def probe_model(cfg):
    validate_config(cfg)
    try:
        with httpx.Client(**client_options(cfg)) as client:
            response = client.get("models")
            response.raise_for_status()
            models = [m["id"] for m in response.json()["data"]]
        if cfg.model not in models:
            raise PreflightError("Model {!r} absent from {}: {}".format(cfg.model, cfg.base_url, models))
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        raise PreflightError("OpenAI-compatible model inventory failed: " + str(exc)) from exc
    return {"checked": True, "model": cfg.model, "base_url": cfg.base_url,
            "check": "model inventory only; tool calling and vision require inference"}


@timed("image.prepare", "planner_observation_images")
def tool_content(result, image_max_edge):
    """Preserve text/image order, including labels identifying each camera."""
    texts, visual = [], []
    for block in result.content:
        if block.type == "text":
            texts.append(block.text)
            visual.append({"type": "text", "text": block.text})
        elif block.type == "image":
            with Image.open(io.BytesIO(base64.b64decode(block.data))) as img:
                img = img.convert("RGB")
                img.thumbnail((image_max_edge, image_max_edge))
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=85)
            encoded = base64.b64encode(buf.getvalue()).decode("ascii")
            visual.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + encoded}})
        else:
            raise RuntimeError("Unsupported MCP result block: " + block.type)
    return texts, visual


def trim_old_images(messages):
    """Keep only the newest visual batch; never discard tool-call/result pairs."""
    for message in messages:
        if isinstance(message.get("content"), list):
            message["content"] = [b if b.get("type") != "image_url" else
                                  {"type": "text", "text": "[Earlier image omitted; see recorded frames.]"}
                                  for b in message["content"]]


class OpenAICompatiblePlannerRuntime:
    name = "openai-compatible"

    def prepare(self, cfg):
        validate_config(cfg)
        self.cfg = cfg

    def describe(self, ctx):
        return {"planner_runtime": self.name, "inherent": {
            "base_url": self.cfg.base_url, "auth": "environment API key" if self.cfg.api_key_env else "none",
            "turn_unit": TURN_UNIT, "cost_usd": "unavailable"}}

    async def run(self, ctx, sink):
        try:
            return await self._run(ctx, sink)
        except Exception as exc:
            # anyio task groups can wrap the useful provider/MCP error.
            while getattr(exc, "exceptions", None):
                exc = exc.exceptions[0]
            return SessionOutcome(turns=sink.planner_turns.count, error=str(exc),
                                  subtype="openai_compatible_error", extra={"turn_unit": TURN_UNIT})

    async def _run(self, ctx, sink):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        cfg = self.cfg
        spec = mcp_launch(ctx.mcp_env)
        server = StdioServerParameters(command=spec["command"], args=spec["args"],
                                       env={**os.environ, **spec["env"]}, cwd=str(ctx.workdir))
        usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0}
        context = NavigationContext(cfg)
        messages = [{"role": "system", "content": ctx.briefing},
                    {"role": "user", "content": ctx.first_prompt}]
        async with stdio_client(server) as (read, write):
            async with ClientSession(read, write, read_timeout_seconds=timedelta(seconds=ctx.timeout)) as session:
                await session.initialize()
                inventory = (await session.list_tools()).tools
                want = set(expected_tools(cfg.condition, cfg.capability_bundle))
                if {t.name for t in inventory} != want:
                    raise RuntimeError("MCP navigation tool inventory mismatch")
                tools = [{"type": "function", "function": {
                    "name": t.name, "description": t.description or "", "parameters": t.inputSchema}}
                    for t in inventory]
                sink.emit("mcp_status", {"status": "connected", "tools": sorted(want)})
                sink.emit("system_init", {"model": ctx.model, "tools": sorted(want)})
                async with httpx.AsyncClient(**client_options(cfg)) as client:
                    with (ctx.workdir / "raw.jsonl").open("w") as raw:
                        # One request per response. Never retry navigation actions.
                        for _ in range(ctx.max_turns):
                            event = context.compact(messages, tools)
                            if event is not None:
                                sink.emit("context_compaction", event)
                            # Only rejected model requests may be retried, never MCP actions.
                            for attempt in range(3):
                                payload = {"model": ctx.model, "messages": messages, "tools": tools,
                                           "tool_choice": "auto", "parallel_tool_calls": False,
                                           "stream": False, "max_tokens": cfg.max_tokens,
                                           "temperature": cfg.temperature, **cfg.extra_body}
                                if ctx.effort:
                                    payload["reasoning_effort"] = ctx.effort
                                request_span = Span("planner.request", "chat_completions",
                                                    streaming=False, first_token_s=None)
                                # EventSink's response window envelopes this HTTP
                                # request. Keep the parent link so self time does not
                                # count the same model wait twice.
                                wait = getattr(sink, "_timing_wait", None)
                                if request_span.enabled and wait is not None and wait.enabled:
                                    request_span.parent_id = wait.span_id
                                with request_span:
                                    import time
                                    request = client.build_request("POST", "chat/completions", json=payload, headers=headers())
                                    response = await client.send(request, stream=True)
                                    if request_span.enabled:
                                        request_span.attributes["first_response_headers_s"] = time.perf_counter() - request_span.start
                                    try:
                                        await response.aread()
                                    finally:
                                        await response.aclose()
                                    request_span.attributes["status_code"] = response.status_code
                                if response.is_error:
                                    if context_length_error(response) and attempt < 2:
                                        event = context.compact(messages, tools, force=True, retry=attempt + 1)
                                        if event is not None:
                                            sink.emit("context_compaction", event)
                                            continue
                                    raise RuntimeError("Chat Completions HTTP {}: {}".format(
                                        response.status_code, response.text[:1500]))
                                response.raise_for_status()
                                break
                            data = response.json()
                            raw.write(json.dumps(data, ensure_ascii=False) + "\n")
                            raw.flush()
                            u = data.get("usage") or {}
                            context.observe_usage(messages, tools, u.get("prompt_tokens"))
                            cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
                            usage["input_tokens"] += max(0, u.get("prompt_tokens", 0) - cached)
                            usage["output_tokens"] += u.get("completion_tokens", 0)
                            usage["cache_read_input_tokens"] += cached
                            choice = data["choices"][0]
                            msg = choice["message"]
                            if msg.get("reasoning_content"):
                                text = msg["reasoning_content"]
                                sink.emit("thinking", {"text": text, "chars": len(text)})
                            if msg.get("content"):
                                sink.emit("assistant_text", {"text": msg["content"]})
                            calls = msg.get("tool_calls") or []
                            if not calls:
                                stopped = bool((sink.last_step_result or {}).get("episode_over"))
                                return SessionOutcome(turns=sink.planner_turns.count, usage=usage,
                                    subtype="success" if stopped else "error_no_tool_call",
                                    error=None if stopped else "Model ended without a navigation tool or STOP; finish_reason=" + str(choice.get("finish_reason")))
                            if len(calls) != 1:
                                raise RuntimeError("Expected one navigation action per response; refusing parallel actions")
                            call = calls[0]
                            name = call["function"]["name"]
                            arguments = json.loads(call["function"]["arguments"])
                            if name not in want or not isinstance(arguments, dict):
                                raise RuntimeError("Invalid navigation function or arguments: " + name)
                            messages.append({"role": "assistant", "content": msg.get("content"), "tool_calls": calls})
                            sink.emit("tool_use", {"id": call["id"], "name": "mcp__env__" + name, "input": arguments})
                            result = await session.call_tool(name, arguments,
                                read_timeout_seconds=timedelta(seconds=ctx.timeout))
                            texts, visual = tool_content(result, cfg.image_max_edge)
                            sink.emit("tool_result", {"tool_use_id": call["id"], "texts": texts, "is_error": result.isError})
                            messages.append({"role": "tool", "tool_call_id": call["id"],
                                             "content": "\n".join(texts) or "Observation images follow."})
                            if any(b["type"] == "image_url" for b in visual):
                                trim_old_images(messages)
                                messages.append({"role": "user", "content": visual})
                            if (sink.last_step_result or {}).get("episode_over"):
                                return SessionOutcome(turns=sink.planner_turns.count, usage=usage,
                                                      subtype="success", extra={"turn_unit": TURN_UNIT})
        return SessionOutcome(turns=sink.planner_turns.count, usage=usage,
                              subtype="error_max_turns", extra={"turn_unit": TURN_UNIT})
