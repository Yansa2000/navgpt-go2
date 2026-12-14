"""Poll action metadata; attach images only to input and completion events."""
import asyncio
import json
import time

from navgpt.timing import requests
from .observation_payload import observation_summary, action_summary


def enabled(ctx):
    return bool(ctx and ctx.mcp_env.get('NAVGPT_CONDITION') in ('go2', 'go2_vla'))


def _capture(ctx):
    env = ctx.mcp_env
    response = requests.post(env['NAVGPT_SERVER_URL'].rstrip('/') + '/call/go2__action_status',
                             json={'inputs': {'task_id': env['NAVGPT_ROBOT_TASK_ID']}},
                             timeout=min(ctx.timeout, 10), proxies={'http': '', 'https': ''})
    response.raise_for_status()
    return response.json()['outputs']


def _observation(ctx):
    """One cached current view per event, never called by the polling loop."""
    env = ctx.mcp_env
    try:
        response = requests.post(env['NAVGPT_SERVER_URL'].rstrip('/') + '/call/go2__observe_forward',
                                 json={'inputs': {'task_id': env['NAVGPT_ROBOT_TASK_ID']}},
                                 timeout=min(ctx.timeout, 10), proxies={'http': '', 'https': ''})
        response.raise_for_status()
    except requests.RequestException as exc:
        if exc.response is not None and exc.response.status_code < 500:
            raise
        return dict(observation_available=False, observation_error=str(exc))
    result = response.json()['outputs']
    if result.get('historical'):
        raise RuntimeError('Current observation endpoint returned a historical image')
    return result


def blocks_for(status, text, *, stream=None):
    actions = stream.actions_for(status) if stream is not None else None
    blocks = [{'type': 'text', 'text': text + '\n当前前向图与动作状态：\n' +
             json.dumps(observation_summary(status, actions), ensure_ascii=False, separators=(',', ':'))}]
    if status.get('rgb'):
        blocks.append({'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + status['rgb']}})
    return blocks


async def event_observation(ctx, sink, stream=None):
    observation = await asyncio.to_thread(_observation, ctx) if enabled(ctx) else {}
    if stream is not None:
        if 'actions' in observation:
            stream.accept({key: value for key, value in observation.items() if key != 'rgb'})
        # Include completions received while fetching the view, without losing
        # results already evicted by the service. Polling remains metadata-only.
        observation = dict(observation, actions=stream.actions_for(stream.latest or {}))
    sink.emit('event_observation', observation_summary(observation))
    return observation


async def prompt_blocks(ctx, text, sink):
    if not enabled(ctx):
        return text
    stream = getattr(ctx, 'motion_status_stream', None)
    status = await event_observation(ctx, sink, stream)
    blocks = blocks_for(status, text)
    if stream:
        stream.mark_delivered(status)
    return blocks


async def codex_prompt(ctx, text, sink):
    blocks = await prompt_blocks(ctx, text, sink)
    return blocks if isinstance(blocks, str) else codex_blocks(blocks)


def codex_blocks(blocks):
    from openai_codex import TextInput, ImageInput
    return [TextInput(blocks[0]['text'])] + ([ImageInput(blocks[1]['image_url']['url'])] if len(blocks) > 1 else [])


async def claude_prompt(ctx, text, sink):
    blocks = await prompt_blocks(ctx, text, sink)
    return blocks if isinstance(blocks, str) else claude_blocks(blocks)


def claude_blocks(blocks):
    content = [{'type': 'text', 'text': blocks[0]['text']}]
    if len(blocks) > 1:
        content.append({'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png',
                                                 'data': blocks[1]['image_url']['url'].split(',', 1)[1]}})
    async def messages():
        yield {'type': 'user', 'message': {'role': 'user', 'content': content}}
    return messages()


async def confirm_wait_stop(ctx, sink):
    """Confirm stationary state before yielding control to user input."""
    if not enabled(ctx):
        return
    def stop():
        env = ctx.mcp_env
        response = requests.post(env['NAVGPT_SERVER_URL'].rstrip('/') + '/call/go2__confirm_stop',
                                 json={'inputs': {'task_id': env['NAVGPT_ROBOT_TASK_ID']}},
                                 timeout=ctx.timeout, proxies={'http': '', 'https': ''})
        response.raise_for_status()
        return response.json()['outputs']
    result = await asyncio.to_thread(stop)
    sink.emit('wait_stop', result)
    if not result.get('stop_confirmed'):
        raise RuntimeError(result.get('reason') or 'Stop was not confirmed before waiting for user input')
    return result


class MotionStatusStream:
    """Poll action metadata; notify the model only about new completed actions."""
    def __init__(self, ctx, sink):
        self.ctx, self.sink = ctx, sink
        self.queue = asyncio.Queue(maxsize=1)
        self.active = False
        self.expected_action = 0
        self.seen_results, self.delivered_results = set(), set()
        self.completed_results, self.recent_results = {}, {}
        self.latest = None
        self.error = None
        self.task = None
        self.period = float(ctx.mcp_env.get('NAVGPT_GO2_STATUS_POLL_INTERVAL_S', 1)) if ctx else 1.

    async def __aenter__(self):
        if enabled(self.ctx) and self.ctx.mcp_env.get('NAVGPT_GO2_ASYNC_ACTIONS') == '1':
            self.ctx.motion_status_stream = self
            self.task = asyncio.create_task(self._run())
        return self

    async def __aexit__(self, *_):
        if self.task:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
        if self.ctx is not None:
            self.ctx.motion_status_stream = None

    def mark_running(self, texts):
        for text in texts:
            try:
                result = json.loads(text)
            except (ValueError, TypeError):
                continue
            if isinstance(result, dict) and result.get('status') == 'running' and type(result.get('action_id')) is int:
                self.expected_action = max(self.expected_action, result['action_id'])
                self.active = True

    def accept(self, status):
        actions = status.get('actions', [])
        if max((a['action_id'] for a in actions), default=0) >= self.expected_action:
            self.active = any(a['status'] == 'running' for a in actions)
        fresh = False
        for action in actions:
            identity = action['action_id']
            if action['status'] != 'running' and identity not in self.seen_results:
                self.seen_results.add(identity)
                self.completed_results[identity] = action
                self.recent_results[identity] = action_summary(action)
                if len(self.recent_results) > 8:
                    self.recent_results.pop(next(iter(self.recent_results)))
                self.sink.emit('action_result', action)
                result = action.get('result', {})
                if result.get('ended') and result.get('stop_confirmed'):
                    self.sink.last_step_result = dict(result, episode_over=True)
                fresh = True
        self.latest = status
        if fresh:
            if not self.queue.empty():
                self.queue.get_nowait()
            self.queue.put_nowait(status)

    @property
    def pending_results(self):
        return bool(self.seen_results - self.delivered_results)

    def mark_delivered(self, status):
        self.delivered_results.update(a['action_id'] for a in status.get('actions', []) if a['status'] != 'running')
        for identity in self.delivered_results:
            self.completed_results.pop(identity, None)

    def actions_for(self, status):
        actions = dict(self.completed_results)
        actions.update((a['action_id'], a) for a in status.get('actions', [])
                       if a['status'] == 'running' or a['action_id'] not in self.delivered_results)
        return list(actions.values())

    def delivery_frame(self, status):
        return dict(status, actions=self.actions_for(status))

    async def _run(self):
        while True:
            started = time.monotonic()
            try:
                self.accept(await asyncio.to_thread(_capture, self.ctx))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.error = exc
                if not self.queue.empty():
                    self.queue.get_nowait()
                self.queue.put_nowait(exc)
                return
            await asyncio.sleep(max(0, self.period - (time.monotonic() - started)))

    async def next_delivery(self):
        while True:
            if self.error:
                raise self.error
            if self.pending_results:
                return self.delivery_frame(self.latest or {})
            status = await self.queue.get()
            if isinstance(status, Exception):
                raise status
            status = self.delivery_frame(self.latest or status)
            if self.pending_results:
                return status

    async def steer(self, turn, *, input_lock=None):
        lock = input_lock if input_lock is not None else asyncio.Lock()
        while True:
            status = await self.next_delivery()
            async with lock:
                status = await event_observation(self.ctx, self.sink, self)
                await turn.steer(codex_blocks(blocks_for(status, '动作完成反馈。')))
                self.mark_delivered(status)

    async def query(self, client, queued):
        await self.next_delivery()
        if 'action_result' in queued:
            return  # Leave later completions for the next response window.
        status = await event_observation(self.ctx, self.sink, self)
        await client.query(claude_blocks(blocks_for(status, '动作完成反馈。')))
        self.mark_delivered(status)
        queued.append('action_result')
