"""Bound Codex silence without cancelling the SDK notification reader on each tick."""
from __future__ import annotations

import asyncio
import time


class CodexIdleTimeout(TimeoutError):
    pass


def event_payload(event):
    return (event.payload.model_dump(mode='json', by_alias=True)
            if hasattr(event.payload, 'model_dump') else event.payload.params)


class CodexWatchdog:
    def __init__(self, idle_timeout, tool_timeout, *, interrupt_timeout=5.0, motion_stream=None):
        self.idle_timeout = idle_timeout
        self.tool_timeout = tool_timeout
        self.interrupt_timeout = interrupt_timeout
        self.motion_stream = motion_stream
        self.motion_deadline = None
        self.inflight = set()
        self.last_event = None
        self.last_progress = time.monotonic()
        self.blocked_until = 0.0
        self.timed_out = False
        self.completed_response = False

    def accept(self, event):
        method, payload = event.method, event_payload(event)
        item = payload.get('item', {})
        kind = item.get('type')
        now = time.monotonic()
        self.last_event = method
        if method == 'item/started':
            if kind == 'mcpToolCall':
                self.inflight.add(item['id'])
                self.blocked_until = now + self.tool_timeout
            elif kind == 'contextCompaction':
                self.blocked_until = now + max(180.0, self.idle_timeout)
            elif kind == 'sleep':
                self.blocked_until = now + item.get('durationMs', 0) / 1000 + self.idle_timeout
            else:
                return
            self.last_progress = now
        elif method == 'item/completed':
            if kind == 'mcpToolCall':
                self.inflight.discard(item['id'])
                if not self.inflight:
                    self.blocked_until = 0.0
                self.last_progress = now
                if not self.timed_out:
                    self.completed_response = True
            elif kind in ('contextCompaction', 'sleep'):
                self.blocked_until = 0.0
                self.last_progress = now
            elif kind == 'agentMessage' and item.get('text'):
                self.last_progress = now
                if not self.timed_out:
                    self.completed_response = True
        elif (method.endswith('/delta') or method.endswith('Delta')) and payload.get('delta'):
            self.last_progress = now
        # User-message echoes, camera frames, accounting and moderation do not
        # prove that the model is responding. In particular, steer must not keep
        # extending the deadline while a stream is stuck.

    async def events(self, turn, sink):
        iterator = turn.stream().__aiter__()
        pending = None
        try:
            while True:
                if pending is None:
                    pending = asyncio.create_task(anext(iterator))
                moving = bool(self.motion_stream and self.motion_stream.active)
                now = time.monotonic()
                if moving and self.motion_deadline is None:
                    self.motion_deadline = now + self.tool_timeout
                elif not moving and self.motion_deadline is not None:
                    # Actual action completion, not periodic camera delivery,
                    # starts a fresh model-response silence window.
                    self.motion_deadline = None
                    self.last_progress = now
                deadline = max(self.last_progress + self.idle_timeout, self.blocked_until)
                if moving:
                    deadline = self.motion_deadline
                remaining = deadline - time.monotonic()
                done = set()
                if remaining > 0:
                    done, _ = await asyncio.wait({pending}, timeout=min(remaining, .25, self.idle_timeout / 4))
                    if not done and time.monotonic() < deadline:
                        continue
                if done:
                    try:
                        event = pending.result()
                    except StopAsyncIteration:
                        return
                    pending = None
                    self.accept(event)
                    yield event
                    if event.method == 'turn/completed':
                        return
                    continue
                self.timed_out = True
                sink.emit('codex_idle_timeout', dict(
                    turn_id=getattr(turn, 'id', None), idle_s=time.monotonic() - self.last_progress,
                    timeout_s=self.idle_timeout, last_event=self.last_event,
                    inflight_tools=sorted(self.inflight)))
                # An interrupt RPC acknowledgement alone does not prove that
                # execution ended. Drain through turn/completed before retrying.
                try:
                    async with asyncio.timeout(self.interrupt_timeout):
                        await turn.interrupt()
                        while True:
                            try:
                                event = await asyncio.shield(pending)
                            except StopAsyncIteration as exc:
                                raise RuntimeError('Codex interrupt stream ended without turn/completed') from exc
                            pending = None
                            self.accept(event)
                            yield event
                            if event.method == 'turn/completed':
                                break
                            pending = asyncio.create_task(anext(iterator))
                except TimeoutError as exc:
                    raise RuntimeError('Codex interrupt was not confirmed within deadline') from exc
                raise CodexIdleTimeout('codex_idle_timeout')
        finally:
            if pending is not None:
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)
            await iterator.aclose()
