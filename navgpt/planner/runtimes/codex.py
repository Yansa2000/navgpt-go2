"""Codex Python SDK adapter over the same NavGPT stdio MCP tool server."""
from __future__ import annotations

import asyncio
import json
import math
import os
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

from ..config import RunConfig
from ..runner import (EpisodeContext, EventSink, PreflightError, SessionOutcome,
                      expected_tools, mcp_launch, throttle_tag)
from ..turns import TURN_UNIT
from .codex_pricing import CODEX_USD_PER_MILLION, estimate_codex_cost


def validate_config(cfg: RunConfig) -> None:
    if cfg.max_budget_usd is not None:
        raise PreflightError("Codex SDK does not report charged USD or enforce a USD cap. "
                             "Set planner.max_budget_usd to null; turn and time limits still apply.")
    for key in ('codex_idle_timeout_s', 'codex_recovery_retry_delay_s'):
        value = getattr(cfg, key)
        if (isinstance(value, bool) or not math.isfinite(value) or value < 0
                or (key == 'codex_idle_timeout_s' and value == 0)):
            raise PreflightError(key + ' must be finite and within its allowed range')
    if type(cfg.codex_recovery_max_retries) is not int or cfg.codex_recovery_max_retries < 0:
        raise PreflightError('codex_recovery_max_retries must be a nonnegative integer')
    if cfg.max_turns is not None and cfg.max_turns < 1:
        raise PreflightError("max_turns must be positive")


def probe_model(cfg: RunConfig) -> dict[str, Any]:
    """Check installed SDK, local login, and advertised model without inference."""
    from openai_codex import Codex, CodexConfig
    validate_config(cfg)
    with Codex(CodexConfig(codex_bin=os.environ.get("NAVGPT_CODEX_BIN") or None)) as client:
        account = client.account()
        if account.account is None:
            raise PreflightError("Codex is not logged in locally. Run codex login on this machine.")
        models = {m.model for m in client.models(include_hidden=True).data}
        if cfg.model not in models:
            raise PreflightError("Codex model {!r} is not advertised by this account; set planner.model to one of {}"
                                 .format(cfg.model, sorted(models)))
    return {"checked": True, "model": cfg.model, "sdk_version": version("openai-codex"),
            "check": "local login and model inventory; inference not probed"}


def _scrub(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: ("<image payload omitted>" if k in ("data", "imageUrl") and isinstance(v, str)
                    and (len(v) > 4096 or value.get("type") in ("image", "base64") or k == "imageUrl") else _scrub(v)) for k, v in value.items()}
    if isinstance(value, list):
        return [_scrub(v) for v in value]
    if isinstance(value, str) and value.startswith("data:image/"):
        return "<image payload omitted>"
    if isinstance(value, str) and value.lstrip().startswith(("{", "[")):
        try:
            parsed = json.loads(value)
        except ValueError:
            return value
        clean = _scrub(parsed)
        return json.dumps(clean, ensure_ascii=False) if clean != parsed else value
    return value




def runtime_config(ctx: EpisodeContext) -> dict[str, Any]:
    """Keep account authentication local, disable unrelated tool providers."""
    # CLI overrides merge by key. Disable every configured external MCP server
    # explicitly, then verify the resulting inventory before submitting a prompt.
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib
    config_path = Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex"))) / "config.toml"
    existing = tomllib.loads(config_path.read_text()) if config_path.exists() else {}
    servers = {name: {"enabled": False} for name in existing.get("mcp_servers", {})}
    servers["env"] = {**mcp_launch(ctx.mcp_env), "enabled": True, "required": True,
                      "startup_timeout_sec": 60, "tool_timeout_sec": ctx.timeout,
                      "enabled_tools": sorted(expected_tools(ctx.mcp_env["NAVGPT_CONDITION"], ctx.mcp_env.get("NAVGPT_CAPABILITY_BUNDLE", "full"))),
                      "default_tools_approval_mode": "approve"}
    disabled = ("shell_tool", "unified_exec", "shell_snapshot", "apps", "plugins", "hooks",
                "multi_agent", "multi_agent_v2", "browser_use", "computer_use", "in_app_browser",
                "image_generation", "view_image", "code_mode", "goals",
                "skill_search", "skill_mcp_dependency_install", "tool_suggest", "memories",
                "remote_plugin", "workspace_dependencies")
    # The pinned runtime routes MCP calls through its code-mode host even when
    # code mode itself is disabled. Keep that transport enabled. Preapprove only
    # this explicit simulator tool allowlist; escalation remains deny_all.
    config = {"mcp_servers": servers, "features": {**{k: False for k in disabled}, "code_mode_host": True},
            "web_search": "disabled", "project_doc_max_bytes": 0,
            "developer_instructions": "",
            "personality": "none"}
    if ctx.mcp_env.get('NAVGPT_CONDITION') in ('go2', 'go2_vla'):
        # Native summaries retain substantial context. A low local-history
        # budget here can cause repeated expensive compaction with little room
        # left for the next observation. Keep the two budgets independent.
        config['model_auto_compact_token_limit'] = int(ctx.mcp_env.get('NAVGPT_CODEX_AUTO_COMPACT_TOKENS', 96000))
        config['model_auto_compact_token_limit_scope'] = 'total'
    return config


class CodexPlannerRuntime:
    name = "codex-sdk"

    def prepare(self, cfg: RunConfig) -> None:
        import openai_codex  # noqa: F401
        validate_config(cfg)
        self.cfg = cfg

    def describe(self, ctx: EpisodeContext) -> dict[str, Any]:
        cfg = getattr(self, 'cfg', None) or RunConfig()
        return {"planner_runtime": self.name, "inherent": {
            "codex_idle_timeout_s": cfg.codex_idle_timeout_s,
            "codex_recovery_max_retries": cfg.codex_recovery_max_retries,
            "codex_recovery_retry_delay_s": cfg.codex_recovery_retry_delay_s,
            "sdk_version": version("openai-codex"), "auth": "local Codex account",
            "service_tier": os.environ.get("NAVGPT_CODEX_SERVICE_TIER", "inherited"),
            "cost_usd": "estimate_from_user_supplied_rates",
            "usd_per_million_tokens": dict(CODEX_USD_PER_MILLION), "turn_unit": TURN_UNIT}}

    async def run(self, ctx: EpisodeContext, sink: EventSink) -> SessionOutcome:
        from ..observations import MotionObservationStream
        async with MotionObservationStream(ctx, sink):
            return await self._run(ctx, sink)

    async def _run(self, ctx: EpisodeContext, sink: EventSink) -> SessionOutcome:
        from openai_codex import AsyncCodex, ApprovalMode, CodexConfig, Sandbox
        from openai_codex.generated.v2_all import ListMcpServerStatusResponse, ReasoningEffort
        # Set startup overrides as well as thread overrides: unrelated global
        # MCP servers must not start even before thread creation.
        settings = runtime_config(ctx)
        if os.environ.get("NAVGPT_CODEX_SERVICE_TIER") == "default":
            settings["service_tier"] = "default"
            settings["features"]["fast_mode"] = False
        def toml(v):
            if isinstance(v, dict):
                return '{' + ', '.join(json.dumps(k) + '=' + toml(x) for k, x in v.items()) + '}'
            return json.dumps(v)
        startup = CodexConfig(codex_bin=os.environ.get("NAVGPT_CODEX_BIN") or None,
            cwd=str(ctx.workdir), config_overrides=tuple(
            k + '=' + toml(v) for k, v in settings.items()))
        usage: dict[str, Any] = {}
        limited = False
        terminal = None
        error = None
        compaction_started = None
        from .codex_watchdog import CodexWatchdog, CodexIdleTimeout
        cfg = getattr(self, 'cfg', None) or RunConfig()
        retries = 0
        recent_tools = []
        async with AsyncCodex(startup) as client:
            thread = await client.thread_start(model=ctx.model, cwd=str(ctx.workdir),
                base_instructions=ctx.briefing, developer_instructions="", config=settings,
                ephemeral=True, approval_mode=ApprovalMode.deny_all, sandbox=Sandbox.read_only)
            # The SDK has no wrapper for MCP server status yet, so ask its client directly.
            for _ in range(120):
                status = await client._client.request("mcpServerStatus/list",
                    {"threadId": thread.id, "limit": 100}, response_model=ListMcpServerStatusResponse)
                active = {s.name: s for s in status.data if s.tools}
                if set(active) - {"env"}:
                    raise RuntimeError("Unexpected Codex MCP servers: " + ', '.join(sorted(active)))
                actual = set(active["env"].tools) if "env" in active else set()
                # Server inventory keys may be raw or namespace-qualified.
                actual = {name.rsplit('__', 1)[-1] for name in actual}
                want = set(expected_tools(ctx.mcp_env["NAVGPT_CONDITION"], ctx.mcp_env.get("NAVGPT_CAPABILITY_BUNDLE", "full")))
                if actual == want:
                    break
                await asyncio.sleep(0.5)
            else:
                raise RuntimeError("Codex MCP inventory mismatch: {} expected {}".format(sorted(actual), sorted(want)))
            sink.emit("mcp_status", {"status": "connected", "tools": sorted(actual)})
            sink.emit("system_init", {"model": ctx.model, "tools": sorted(actual), "thread_id": thread.id})
            from ..conversation import steer_messages
            from ..observations import codex_prompt
            async def prepare_input(text):
                return await codex_prompt(ctx, text, sink)
            prompt = ctx.first_prompt
            while True:
                stream = getattr(ctx, "observation_stream", None)
                if stream and stream.task:
                    stream.response_finished()
                # Bound the start RPC as well; a failed start has unknown outcome
                # and therefore must not be blindly resubmitted.
                turn = await asyncio.wait_for(
                    thread.turn(await prepare_input(prompt), effort=ReasoningEffort(ctx.effort) if ctx.effort else None),
                    timeout=cfg.codex_idle_timeout_s)
                watchdog = CodexWatchdog(cfg.codex_idle_timeout_s, ctx.timeout, motion_stream=stream)
                idle_timeout = False
                events = watchdog.events(turn, sink)
                input_lock = asyncio.Lock()
                delivery = asyncio.create_task(steer_messages(turn, ctx.user_messages, prepare_input, input_lock=input_lock)) if ctx.user_messages else None
                stream = getattr(ctx, "observation_stream", None)
                live_delivery = asyncio.create_task(stream.steer(turn, input_lock=input_lock)) if stream and stream.task else None
                try:
                    with (ctx.workdir / "raw.jsonl").open("a") as raw:
                        async for event in events:
                            if event.method.endswith("/delta") or event.method.endswith("Delta"):
                                sink.mark_first_stream_delta(event.method)
                            payload = event.payload.model_dump(mode="json", by_alias=True) if hasattr(event.payload, "model_dump") else event.payload.params
                            raw.write(json.dumps({"type": event.method, "msg": _scrub(payload)}) + '\n')
                            raw.flush()
                            if event.method in ("item/started", "item/completed"):
                                item = payload.get("item", {})
                                kind = item.get("type")
                                if (stream and stream.task and event.method == 'item/completed'
                                        and kind in ('mcpToolCall', 'agentMessage')):
                                    stream.response_finished(reason=kind, item_id=item.get("id"))
                                if kind == "mcpToolCall":
                                    if event.method == "item/started":
                                        sink.emit("tool_use", {"id": item["id"], "name": "mcp__env__" + item["tool"], "input": item["arguments"]})
                                    else:
                                        texts = [p["text"] for p in (item.get("result") or {}).get("content", []) if p.get("type") == "text"]
                                        sink.emit("tool_result", {"tool_use_id": item["id"], "texts": _scrub(texts),
                                                                  "is_error": bool(item.get("error") or (item.get("result") or {}).get("isError"))})
                                        recent_tools.append({'tool': item['tool'], 'arguments': item['arguments'],
                                                             'texts': _scrub(texts), 'error': item.get('error')})
                                        recent_tools[:] = recent_tools[-8:]
                                        if stream and stream.task:
                                            stream.mark_running(texts)
                                        if item.get("error"):
                                            error = str(item["error"])
                                elif event.method == "item/completed" and kind == "agentMessage":
                                    text = item.get("text", "")
                                    sink.emit("assistant_text", {"text": text})
                                    if throttle_tag(text):
                                        error = throttle_tag(text)
                                elif event.method == "item/completed" and kind == "reasoning":
                                    text = '\n'.join(item.get("summary") or [])
                                    sink.emit("thinking", {"text": text, "chars": len(text)})
                                elif kind == 'contextCompaction':
                                    if event.method == 'item/started':
                                        compaction_started = time.monotonic()
                                        sink.emit('context_compaction_start', {
                                            'token_limit': settings.get('model_auto_compact_token_limit')})
                                    else:
                                        sink.emit('context_compaction', {'reason': 'sdk_history_budget',
                                            'token_limit': settings.get('model_auto_compact_token_limit'),
                                            'duration_s': (time.monotonic() - compaction_started
                                                           if compaction_started is not None else None)})
                                        compaction_started = None
                                elif kind in ("commandExecution", "fileChange", "webSearch", "dynamicToolCall"):
                                    await turn.interrupt()
                                    raise RuntimeError("Unexpected non-navigation tool: " + str(kind))
                            elif event.method == "thread/tokenUsage/updated":
                                usage = payload["tokenUsage"]["total"]
                                sink.emit("planner_usage", {"usage": {
                                    "input_tokens": max(0, usage.get("inputTokens", 0) - usage.get("cachedInputTokens", 0)),
                                    "output_tokens": usage.get("outputTokens", 0),
                                    "cache_read_input_tokens": usage.get("cachedInputTokens", 0)}})
                            elif event.method == "turn/completed":
                                terminal = payload["turn"]
                            # Enforce the same feedback/response unit we report. Wait
                            # for this response's tools to finish before interrupting;
                            # accounting notifications cannot consume the turn budget.
                            if (ctx.max_turns is not None and event.method == "item/completed" and
                                    payload.get("item", {}).get("type") == "mcpToolCall" and
                                    sink.planner_turns.count >= ctx.max_turns and
                                    not sink.planner_turns.pending and not limited):
                                limited = True
                                await turn.interrupt()
                except CodexIdleTimeout:
                    idle_timeout = True
                except asyncio.CancelledError:
                    try:
                        await asyncio.wait_for(asyncio.shield(turn.interrupt()), timeout=5)
                    except (Exception, asyncio.CancelledError):
                        pass
                    raise
                finally:
                    await events.aclose()
                    if live_delivery:
                        live_delivery.cancel()
                        await asyncio.gather(live_delivery, return_exceptions=True)
                    if delivery:
                        delivery.cancel()
                        await asyncio.gather(delivery, return_exceptions=True)
                if idle_timeout:
                    if limited or error or (sink.last_step_result or {}).get('ended'):
                        break
                    if watchdog.completed_response:
                        retries = 0
                    if watchdog.inflight:
                        error = 'codex_idle_timeout: tool outcome unknown; recovery aborted'
                        break
                    if retries >= cfg.codex_recovery_max_retries:
                        error = 'codex_idle_timeout: recovery retries exhausted'
                        sink.emit('codex_recovery_exhausted', {'retries': retries, 'error': error})
                        break
                    if stream and stream.task:
                        # A new inference must not overlap an outstanding robot
                        # action, or override cancellation/manual takeover.
                        from ..observations import _capture, confirm_wait_stop
                        observation = await asyncio.to_thread(_capture, ctx)
                        stream.accept(observation)
                        if (observation.get('motion_active') or observation.get('cancelled')
                                or observation.get('ended') or observation.get('locked')):
                            error = 'codex_idle_timeout: robot is active or task revoked; recovery aborted'
                            break
                        await asyncio.wait_for(confirm_wait_stop(ctx, sink), timeout=cfg.go2_stop_timeout_s)
                    retries += 1
                    delay = min(30.0, cfg.codex_recovery_retry_delay_s * 2 ** (retries - 1))
                    sink.emit('codex_recovery', {'thread_id': thread.id, 'turn_id': getattr(turn, 'id', None),
                                               'attempt': retries, 'max_retries': cfg.codex_recovery_max_retries,
                                               'delay_s': delay})
                    await asyncio.sleep(delay)
                    prompt = ('上一次规划响应因长时间无有效输出已中断。继续原任务，保留用户的最新要求。'
                              '下面是最近已调用工具及返回结果；不得重放这些调用。根据最新图像、位姿和实际动作结果重新规划。\n'
                              + json.dumps(recent_tools, ensure_ascii=False))
                    if stream and stream.task:
                        from ..observation_payload import observation_summary
                        prompt += '\n最近实际动作结果：' + json.dumps(
                            observation_summary(stream.latest, list(stream.recent_results.values())),
                            ensure_ascii=False)
                    terminal = None
                    compaction_started = None
                    continue
                if watchdog.completed_response:
                    retries = 0
                if (stream and stream.task and (stream.active or stream.pending_results or stream.waiting_for_frame) and not limited and not error
                        and terminal and terminal.get('status') == 'completed'
                        and not (sink.last_step_result or {}).get('ended')):
                    message = None
                    if stream.waiting_for_frame:
                        message = await stream.wait_for_recovery_or_message()
                    else:
                        await stream.next_frame()
                    prompt = message['text'] if message else '依据最新图像和 action_id 的实际反馈继续任务；动作未结束时可以监测或抢占。'
                    if message:
                        ctx.user_messages.acknowledge(message)
                    terminal = None
                    continue
                if (ctx.user_messages and not (sink.last_step_result or {}).get('ended')
                        and ctx.max_turns is not None and sink.planner_turns.count >= ctx.max_turns):
                    limited = True
                if (not ctx.user_messages or limited or error or not terminal
                        or terminal.get('status') != 'completed'
                        or (sink.last_step_result or {}).get('ended')):
                    break
                from ..observations import confirm_wait_stop
                await confirm_wait_stop(ctx, sink)
                message = await ctx.user_messages.receive(waiting=True)
                prompt = message['text']
                ctx.user_messages.acknowledge(message)
                terminal = None
        truncated = limited and terminal is not None and terminal.get("status") in ("interrupted", "completed")
        subtype = "error_max_turns" if truncated else "success"
        if not terminal:
            error = error or "Codex stream ended without turn/completed"
        elif terminal.get("status") != "completed" and not truncated and not error:
            error = str(terminal.get("error") or terminal.get("status"))
            subtype = "codex_error"
        if error and error.startswith('codex_idle_timeout'):
            subtype = 'codex_idle_timeout'
        if error and throttle_tag(error):
            error = throttle_tag(error)
        normalized = {}
        if usage.get("inputTokens") is not None:
            normalized["input_tokens"] = max(0, usage["inputTokens"] - usage.get("cachedInputTokens", 0))
        if usage.get("outputTokens") is not None:
            normalized["output_tokens"] = usage["outputTokens"]
        if usage.get("cachedInputTokens") is not None:
            normalized["cache_read_input_tokens"] = usage["cachedInputTokens"]
        cost_estimate = estimate_codex_cost(normalized)
        return SessionOutcome(turns=sink.planner_turns.count, cost_usd=cost_estimate["total_usd"],
                              usage=normalized, error=error,
                              subtype=subtype, extra={"thread_id": thread.id,
                              "turn_unit": TURN_UNIT, "codex_usage": usage,
                              "cost_estimate": cost_estimate})
