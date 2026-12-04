"""Chat Completions planner with the existing stdio MCP navigation server.

No provider SDK or Codex login is required. Images follow tool results as user
content, since many compatible servers accept only text in tool messages.
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import math
import time
from datetime import timedelta
from contextlib import AsyncExitStack
from itertools import count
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
    if (min(cfg.max_tokens, cfg.image_max_edge, cfg.request_timeout_s) <= 0
            or (cfg.max_turns is not None and cfg.max_turns <= 0)):
        raise PreflightError("Planner token, image, turn and timeout limits must be positive")
    if min(cfg.context_budget_tokens, cfg.context_recent_turns) <= 0 or cfg.context_memory_chars < 1024:
        raise PreflightError("Context budget/recent turns must be positive; memory must be >= 1024 chars")
    if cfg.temperature < 0:
        raise PreflightError("planner.temperature must be nonnegative")
    if not math.isfinite(cfg.temperature) or not math.isfinite(cfg.request_timeout_s):
        raise PreflightError("Planner temperature and timeout must be finite")
    if (cfg.request_max_retries < 0 or cfg.request_retry_delay_s < 0
            or not math.isfinite(cfg.request_retry_delay_s)):
        raise PreflightError("Planner retry count and delay must be nonnegative and finite")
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
                timeout=cfg.request_timeout_s, trust_env=not local,
                # Retire idle sockets before vLLM's default five-second close;
                # motion between requests can land exactly on that boundary.
                limits=httpx.Limits(keepalive_expiry=2.0))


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


def trim_old_images(messages, keep_images=0):
    """Bound image history without discarding tool-call/result pairs."""
    remaining = keep_images
    for message in reversed(messages):
        if isinstance(message.get('content'), list):
            for index in range(len(message['content']) - 1, -1, -1):
                block = message['content'][index]
                if block.get('type') == 'image_url':
                    if remaining:
                        remaining -= 1
                    else:
                        message['content'][index] = {'type': 'text', 'text': '[Earlier image omitted; keyframes retained at annotated nodes.]'}


def visual_batch(visual, call_id):
    """Attach image labels in order without duplicating structured tool feedback."""
    blocks = []
    for block in visual:
        if block['type'] == 'text':
            try:
                structured = json.loads(block['text'])
            except ValueError:
                structured = None
            if isinstance(structured, (dict, list)) or len(block['text']) > 1024:
                continue
        blocks.append(dict(block))
    label = 'Images for tool call ' + call_id
    if blocks and blocks[0]['type'] == 'text':
        blocks[0]['text'] = label + '\n' + blocks[0]['text']
    else:
        blocks.insert(0, {'type': 'text', 'text': label})
    return blocks


async def read_model_response(client, request, request_span):
    """Read and close the response within the caller's total request deadline."""
    response = await client.send(request, stream=True)
    if request_span.enabled:
        request_span.attributes["first_response_headers_s"] = time.perf_counter() - request_span.start
    try:
        await response.aread()
        return response
    finally:
        await response.aclose()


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
            from ..observations import MotionObservationStream
            async with MotionObservationStream(ctx, sink):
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
                async with AsyncExitStack() as clients:
                    client = await clients.enter_async_context(httpx.AsyncClient(**client_options(cfg)))
                    with (ctx.workdir / "raw.jsonl").open("w") as raw:
                        # Retry inference transport failures, never navigation actions.
                        for response_index in (count() if ctx.max_turns is None else range(ctx.max_turns)):
                            if ctx.user_messages:
                                while (message := ctx.user_messages.poll()) is not None:
                                    messages.append({'role': 'user', 'content': message['text']})
                                    ctx.user_messages.acknowledge(message)
                            # Tool images already supply the next decision. Add a cached
                            # current view for startup or a new user message without one.
                            from ..observations import prompt_blocks, enabled as automatic_images
                            last = messages[-1]
                            has_image = (isinstance(last.get('content'), list) and
                                         any(b.get('type') == 'image_url' for b in last['content']))
                            stream = getattr(ctx, 'observation_stream', None)
                            if automatic_images(ctx) and (not has_image or (stream and stream.task and stream.pending_results)) and not (sink.last_step_result or {}).get('ended'):
                                initial = not any(m.get('role') == 'assistant' for m in messages)
                                text = ('\n'.join(m['content'] for m in messages[1:]
                                                 if isinstance(m.get('content'), str))
                                        if initial else '当前环境自动更新。')
                                visual = await prompt_blocks(ctx, text, sink)
                                trim_old_images(messages, max(0, cfg.go2_planner_history_images - 1) if cfg.platform == "go2" else 0)
                                if initial:
                                    # Keep the initial multimodal prompt inside the pinned
                                    # task prefix; history compaction expects complete
                                    # assistant/tool exchanges after that prefix.
                                    messages[1:] = [{'role': 'user', 'content': visual}]
                                else:
                                    messages.append({'role': 'user', 'content': visual})
                            event = context.compact(messages, tools)
                            if event is not None:
                                sink.emit("context_compaction", event)
                            # No robot action runs until a complete response is received.
                            for attempt in range(cfg.request_max_retries + 1):
                                payload = {"model": ctx.model, "messages": messages, "tools": tools,
                                           "tool_choice": "none" if (sink.last_step_result or {}).get("episode_over") else "auto", "parallel_tool_calls": False,
                                           "stream": False, "max_tokens": cfg.max_tokens,
                                           "temperature": cfg.temperature, **cfg.extra_body}
                                if ctx.effort:
                                    payload["reasoning_effort"] = ctx.effort
                                request_id = sink.record_planner_input(payload, attempt=attempt + 1, save_images=cfg.live and cfg.platform != "go2")
                                request_span = Span("planner.request", "chat_completions",
                                                    streaming=False, first_token_s=None)
                                # EventSink's response window envelopes this HTTP
                                # request. Keep the parent link so self time does not
                                # count the same model wait twice.
                                wait = getattr(sink, "_timing_wait", None)
                                if request_span.enabled and wait is not None and wait.enabled:
                                    request_span.parent_id = wait.span_id
                                requested_at = time.perf_counter()
                                request_error = None
                                try:
                                    with request_span:
                                        request = client.build_request("POST", "chat/completions", json=payload, headers=headers())
                                        response = await asyncio.wait_for(
                                            read_model_response(client, request, request_span),
                                            timeout=cfg.request_timeout_s)
                                        request_span.attributes["status_code"] = response.status_code
                                        if response.is_error:
                                            request_error = response.text[:1500]
                                except (httpx.NetworkError, httpx.RemoteProtocolError,
                                        httpx.TimeoutException, asyncio.TimeoutError) as exc:
                                    if isinstance(exc, asyncio.TimeoutError) and not str(exc):
                                        exc = asyncio.TimeoutError(
                                            f"Model request exceeded {cfg.request_timeout_s:g}s total timeout")
                                    request_error = type(exc).__name__ + ': ' + str(exc)
                                    if attempt >= cfg.request_max_retries:
                                        raise exc
                                    delay = min(cfg.request_retry_delay_s * 2 ** min(attempt, 10), 30.0)
                                    sink.emit("planner_retry", {"request_id": request_id,
                                                              "attempt": attempt + 1,
                                                              "delay_s": delay,
                                                              "reconnect": True,
                                                              "reason": request_error})
                                    # Drop pooled connections, including a stale SSH-forwarded socket.
                                    await client.aclose()
                                    await asyncio.sleep(delay)
                                    client = await clients.enter_async_context(
                                        httpx.AsyncClient(**client_options(cfg)))
                                    continue
                                except BaseException as exc:
                                    request_error = type(exc).__name__ + ': ' + str(exc)
                                    raise
                                finally:
                                    sink.emit("planner_request", {"duration_s": time.perf_counter() - requested_at,
                                                                 "request_id": request_id,
                                                                 "error": request_error,
                                                                 "status_code": request_span.attributes.get('status_code')})
                                if response.is_error:
                                    if context_length_error(response) and attempt < cfg.request_max_retries:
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
                            if u:
                                sink.emit("planner_usage", {"usage": dict(usage)})
                            choice = data["choices"][0]
                            msg = choice["message"]
                            sink.emit('planner_response', dict(request_id=request_id, message=msg,
                                                               finish_reason=choice.get('finish_reason')))
                            if msg.get("reasoning_content"):
                                text = msg["reasoning_content"]
                                sink.emit("thinking", {"text": text, "chars": len(text)})
                            if msg.get("content"):
                                sink.emit("assistant_text", {"text": msg["content"]})
                            calls = msg.get("tool_calls") or []
                            if cfg.platform == "go2" and (sink.last_step_result or {}).get("episode_over"):
                                return SessionOutcome(turns=sink.planner_turns.count, usage=usage, subtype="success",
                                                      extra={"turn_unit": TURN_UNIT})
                            if not calls and stream and stream.task and (stream.active or stream.pending_results or stream.waiting_for_frame):
                                messages.append({'role': 'assistant', 'content': msg.get('content') or '继续监测当前动作。'})
                                if stream.waiting_for_frame:
                                    message = await stream.wait_for_recovery_or_message()
                                    if message:
                                        messages.append({'role': 'user', 'content': message['text']})
                                        ctx.user_messages.acknowledge(message)
                                else:
                                    await stream.next_delivery()
                                continue
                            if not calls:
                                if ctx.user_messages and not (sink.last_step_result or {}).get('ended'):
                                    if ctx.max_turns is not None and response_index + 1 >= ctx.max_turns:
                                        return SessionOutcome(turns=sink.planner_turns.count, usage=usage, subtype='error_max_turns')
                                    messages.append({'role': 'assistant', 'content': msg.get('content') or ''})
                                    from ..observations import confirm_wait_stop
                                    await confirm_wait_stop(ctx, sink)
                                    message = await ctx.user_messages.receive(waiting=True)
                                    messages.append({'role': 'user', 'content': message['text']})
                                    ctx.user_messages.acknowledge(message)
                                    continue
                                stopped = bool((sink.last_step_result or {}).get("episode_over"))
                                return SessionOutcome(turns=sink.planner_turns.count, usage=usage,
                                    subtype="success" if stopped else "error_no_tool_call",
                                    error=None if stopped else "Model ended without a navigation tool or STOP; finish_reason=" + str(choice.get("finish_reason")))
                            if ctx.user_messages and ctx.user_messages.poll():
                                messages.append({'role': 'assistant', 'content': msg.get('content') or
                                                 '[Proposed action withheld because a new user message arrived.]'})
                                continue
                            if len(calls) != 1:
                                raise RuntimeError("Expected one navigation action per response; refusing parallel actions")
                            call = calls[0]
                            name = call["function"]["name"]
                            arguments = json.loads(call["function"]["arguments"])
                            if name not in want or not isinstance(arguments, dict):
                                raise RuntimeError("Invalid navigation function or arguments: " + name)
                            messages.append({"role": "assistant", "content": msg.get("content"), "tool_calls": calls})
                            sink.emit("tool_use", {"id": call["id"], "name": "mcp__env__" + name,
                                                   "input": arguments, "request_id": request_id})
                            result = await session.call_tool(name, arguments,
                                read_timeout_seconds=timedelta(seconds=ctx.timeout))
                            texts, visual = tool_content(result, cfg.image_max_edge)
                            sink.emit("tool_result", {"tool_use_id": call["id"], "texts": texts, "is_error": result.isError})
                            if stream and stream.task:
                                stream.mark_running(texts)
                            messages.append({"role": "tool", "tool_call_id": call["id"],
                                             "content": "\n".join(texts) or "Observation images follow."})
                            if any(b["type"] == "image_url" for b in visual):
                                count_images = sum(b["type"] == "image_url" for b in visual)
                                trim_old_images(messages, max(0, cfg.go2_planner_history_images - count_images) if cfg.platform == "go2" else 0)
                                messages.append({"role": "user", "content": visual_batch(visual, call['id'])})
                                if cfg.platform == "go2":
                                    trim_old_images(messages, cfg.go2_planner_history_images)
                            if cfg.platform != "go2" and (sink.last_step_result or {}).get("episode_over"):
                                return SessionOutcome(turns=sink.planner_turns.count, usage=usage,
                                                      subtype="success", extra={"turn_unit": TURN_UNIT})
        if (sink.last_step_result or {}).get("episode_over"):
            return SessionOutcome(turns=sink.planner_turns.count, usage=usage, subtype="success")
        return SessionOutcome(turns=sink.planner_turns.count, usage=usage,
                              subtype="error_max_turns", extra={"turn_unit": TURN_UNIT})
