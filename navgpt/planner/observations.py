"""Automatic Go2 camera input, independent of the model's tool inventory."""
import asyncio
import json
import time

from navgpt.timing import requests
from .observation_payload import observation_summary, action_summary


def enabled(ctx):
    return bool(ctx and ctx.mcp_env.get('NAVGPT_CONDITION') in ('go2', 'go2_vla'))


def _capture(ctx):
    env = ctx.mcp_env
    try:
        response = requests.post(env['NAVGPT_SERVER_URL'].rstrip('/') + '/call/go2__planner_observation',
                                 json={'inputs': {'task_id': env['NAVGPT_ROBOT_TASK_ID']}},
                                 timeout=min(ctx.timeout, 10), proxies={'http': '', 'https': ''})
        response.raise_for_status()
    except requests.RequestException as exc:
        if exc.response is not None and exc.response.status_code < 500:
            raise  # Ownership/authorization errors require driver intervention.
        return dict(observation_available=False, observation_error=str(exc), historical=False)
    result = response.json()['outputs']
    if result.get('historical') or (not result.get('rgb') and not result.get('observation_error')):
        raise RuntimeError('No fresh current Go2 image available for Planner input')
    return result


async def prompt_blocks(ctx, text, sink):
    """Read the cached frame once at input delivery; no stop RPC or frame wait."""
    if not enabled(ctx):
        return text
    started = time.perf_counter()
    stream = getattr(ctx, 'observation_stream', None)
    if stream is not None and stream.task:
        if stream.error:
            raise stream.error
        observation = stream.latest
        if observation is None or max((a['action_id'] for a in observation.get('actions', [])), default=0) < stream.expected_action:
            observation = await asyncio.to_thread(_capture, ctx)
            stream.accept(observation)
        observation = stream.delivery_frame(observation)
    else:
        observation = await asyncio.to_thread(_capture, ctx)
    metadata = {key: value for key, value in observation.items() if key != 'rgb'}
    sink.emit('automatic_observation', dict(metadata, delivery_s=time.perf_counter() - started))
    blocks = blocks_for(observation, text, stream=stream)
    if stream is not None and stream.task:
        stream.mark_delivered(observation)
    return blocks


def blocks_for(observation, text, *, stream=None):
    actions = stream.actions_for(observation) if stream is not None else None
    metadata = observation_summary(observation, actions)
    if not observation.get('rgb'):
        text += '\nCamera temporarily unavailable. Remain stopped and wait for a fresh automatic image; keep the task open.'
    blocks = [{'type': 'text', 'text': text + '\n当前前向图与异步动作状态（按 action_id 对应结果）：\n' +
               json.dumps(metadata, ensure_ascii=False, separators=(',', ':'))}]
    if observation.get('rgb'):
        blocks.append({'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + observation['rgb']}})
    return blocks


async def codex_prompt(ctx, text, sink):
    blocks = await prompt_blocks(ctx, text, sink)
    if isinstance(blocks, str):
        return blocks
    from openai_codex import TextInput, ImageInput
    return [TextInput(blocks[0]['text'])] + ([ImageInput(blocks[1]['image_url']['url'])] if len(blocks) > 1 else [])


async def claude_prompt(ctx, text, sink):
    blocks = await prompt_blocks(ctx, text, sink)
    if isinstance(blocks, str):
        return blocks
    return claude_blocks(blocks)


def claude_blocks(blocks):
    content = [{'type': 'text', 'text': blocks[0]['text']}]
    if len(blocks) > 1:
        content.append({'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png',
                                                 'data': blocks[1]['image_url']['url'].split(',', 1)[1]}})
    async def messages():
        yield {'type': 'user', 'message': {'role': 'user', 'content': content}}
    return messages()


async def confirm_wait_stop(ctx, sink):
    """The driver, not a camera tool, confirms stationary state before user waits."""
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


class MotionObservationStream:
    """One periodic producer and a latest-only mailbox; never queue slow inference."""
    def __init__(self, ctx, sink):
        self.ctx, self.sink = ctx, sink
        self.queue = asyncio.Queue(maxsize=1)
        self.active = False
        self.expected_action = 0
        self.seen_results = set()
        self.delivered_results = set()
        self.completed_results = {}
        self.recent_results = {}
        self.last_delivery = float('-inf')
        self.last_observation_id = None
        self.response_ready = True
        self.response_epoch = 0
        self.steer_sequence = 0
        self.min_interval = float(ctx.mcp_env.get('NAVGPT_GO2_OBSERVATION_MIN_INTERVAL_S', 3)) if ctx else 3.0
        self.latest = None
        self.error = None
        self.task = None
        self.waiting_for_frame = False
        self.outage_notice_pending = False
        self.recovery_pending = False
        self.outage_stop_confirmed = False
        self.available = asyncio.Event()

    async def __aenter__(self):
        if enabled(self.ctx) and self.ctx.mcp_env.get('NAVGPT_GO2_ASYNC_ACTIONS') == '1':
            self.ctx.observation_stream = self
            self.task = asyncio.create_task(self._run())
        return self

    async def __aexit__(self, *_):
        if self.task:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
        if self.ctx is not None:
            self.ctx.observation_stream = None

    def mark_running(self, texts):
        for text in texts:
            try:
                result = json.loads(text)
            except (ValueError, TypeError):
                continue
            if isinstance(result, dict) and isinstance(result.get('observation'), dict):
                self.last_delivery = time.monotonic()
                self.last_observation_id = result['observation'].get('observation_id')
            if isinstance(result, dict) and result.get('status') == 'running' and type(result.get('action_id')) is int:
                self.expected_action = max(self.expected_action, result['action_id'])
                self.active = True
                while not self.queue.empty():
                    self.queue.get_nowait()

    def accept(self, observation):
        if observation.get('rgb'):
            if self.waiting_for_frame:
                self.recovery_pending = True
                self.sink.emit('observation_recovered', {'observation_id': observation.get('observation_id')})
            self.waiting_for_frame = False
            self.outage_stop_confirmed = False
            self.available.set()
        else:
            if not self.waiting_for_frame:
                self.outage_notice_pending = True
                self.sink.emit('observation_wait', {k: observation.get(k) for k in
                    ('observation_error', 'frame_source_age_s', 'frame_receive_age_s', 'rgbd_last_rejection')})
            self.waiting_for_frame = True
            self.available.clear()
        actions = observation.get('actions', [])
        if max((a['action_id'] for a in actions), default=0) >= self.expected_action:
            self.active = any(a['status'] == 'running' for a in actions)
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
                if result.get('ended') is True and result.get('stop_confirmed') is True:
                    self.sink.last_step_result = dict(result, episode_over=True)
        self.latest = observation
        if not self.queue.empty():
            self.queue.get_nowait()
        self.queue.put_nowait(observation)

    @property
    def pending_results(self):
        return bool(self.seen_results - self.delivered_results)

    def mark_delivered(self, observation):
        """Acknowledge only completed results included in the delivered frame."""
        self.delivered_results.update(a['action_id'] for a in observation.get('actions', [])
                                      if a['status'] != 'running')
        for identity in self.delivered_results:
            self.completed_results.pop(identity, None)
        self.last_delivery = time.monotonic()
        self.last_observation_id = observation.get('observation_id')
        if observation.get('rgb'):
            self.recovery_pending = False
        else:
            self.outage_notice_pending = False

    def actions_for(self, observation):
        """Include active actions and undelivered results, even after service eviction."""
        actions = dict(self.completed_results)
        actions.update((a['action_id'], a) for a in observation.get('actions', [])
                       if a['status'] == 'running' or a['action_id'] not in self.delivered_results)
        return list(actions.values())

    def delivery_frame(self, observation):
        return dict(observation, actions=self.actions_for(observation))

    def response_finished(self, reason=None, item_id=None):
        self.response_epoch += 1
        self.response_ready = True
        self.sink.emit('codex_response_ready', {'epoch': self.response_epoch,
                                               'reason': reason, 'item_id': item_id})

    def should_deliver(self, observation, *, codex=False):
        if self.pending_results or self.outage_notice_pending or self.recovery_pending:
            return True  # Completion and failure feedback bypass the periodic throttle.
        if self.waiting_for_frame:
            return False
        if not self.active or (codex and not self.response_ready):
            return False
        identity = observation.get('observation_id')
        if identity is not None and identity == self.last_observation_id:
            return False
        return time.monotonic() - self.last_delivery >= self.min_interval

    async def _run(self):
        period = 1 / float(self.ctx.mcp_env.get('NAVGPT_GO2_OBSERVATION_HZ', 1))
        while True:
            started = time.monotonic()
            try:
                observation = await asyncio.to_thread(_capture, self.ctx)
                self.accept(observation)
                if not observation.get('rgb') and not self.outage_stop_confirmed:
                    await confirm_wait_stop(self.ctx, self.sink)
                    self.outage_stop_confirmed = True
                if observation.get('rgb'):
                    self.sink.emit('live_frame', {k: observation.get(k) for k in
                        ('observation_id', 'sampled_monotonic', 'pose', 'motion_active', 'window_observation_ids')})
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.error = exc
                if not self.queue.empty():
                    self.queue.get_nowait()
                self.queue.put_nowait(exc)
                self.available.set()
                return
            await asyncio.sleep(max(0, period - (time.monotonic() - started)))

    async def next_frame(self):
        while True:
            observation = await self.queue.get()
            if isinstance(observation, Exception):
                raise observation
            if (not observation.get('rgb') or
                    max((a['action_id'] for a in observation.get('actions', [])), default=0) >= self.expected_action):
                return observation

    async def wait_until_available(self):
        while True:
            if self.error:
                raise self.error
            if self.latest and self.latest.get('rgb') and not self.waiting_for_frame:
                return self.latest
            await self.available.wait()

    async def wait_for_recovery_or_message(self):
        """Wait without model calls while keeping user cancellation responsive."""
        recovery = asyncio.create_task(self.wait_until_available())
        inbox = getattr(self.ctx, 'user_messages', None)
        message = asyncio.create_task(inbox.receive()) if inbox else None
        tasks = [recovery] + ([message] if message else [])
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            if message in done:
                return message.result()
            recovery.result()
            return None
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def next_delivery(self):
        while True:
            observation = self.delivery_frame(await self.next_frame())
            if self.should_deliver(observation):
                return observation

    async def steer(self, turn, *, input_lock=None):
        from openai_codex import TextInput, ImageInput
        lock = input_lock if input_lock is not None else asyncio.Lock()
        while True:
            frame = await self.next_frame()
            async with lock:
                # A user-message delivery may have held the lock while newer
                # action feedback arrived. Coalesce before building the payload.
                observation = self.delivery_frame(self.latest or frame)
                if not self.should_deliver(observation, codex=True):
                    continue
                blocks = blocks_for(observation, '最新画面与动作反馈。', stream=self)
                self.steer_sequence += 1
                metadata = {'turn_id': getattr(turn, 'id', None), 'source': 'observation',
                            'sequence': self.steer_sequence, 'observation_id': observation.get('observation_id'),
                            'response_epoch': self.response_epoch,
                            'motion_active': observation.get('motion_active'),
                            'actions': [{'action_id': a['action_id'], 'status': a['status']}
                                        for a in observation.get('actions', [])]}
                ready = self.response_ready
                # Reserve the response slot BEFORE awaiting the RPC. A model
                # response that completes during the RPC must stay visible.
                self.response_ready = False
                started = time.monotonic()
                self.sink.emit('codex_steer_started', metadata)
                try:
                    await turn.steer([TextInput(blocks[0]['text'])] +
                                     ([ImageInput(blocks[1]['image_url']['url'])] if len(blocks) > 1 else []))
                    self.mark_delivered(observation)
                    self.sink.emit('codex_steer_ack', dict(metadata, duration_s=time.monotonic() - started,
                                   response_epoch_after=self.response_epoch, response_ready=self.response_ready))
                except asyncio.CancelledError:
                    self.response_ready = self.response_ready or ready
                    self.sink.emit('codex_steer_cancelled', dict(metadata, duration_s=time.monotonic() - started))
                    raise
                except Exception as exc:
                    self.response_ready = self.response_ready or ready
                    self.sink.emit('codex_steer_failed', dict(metadata, duration_s=time.monotonic() - started,
                                                            error=f'{type(exc).__name__}: {exc}'))
                    return

    async def query(self, client, queued):
        while True:
            observation = self.delivery_frame(await self.next_frame())
            if not self.should_deliver(observation):
                continue
            blocks = blocks_for(observation, '最新画面与动作反馈。', stream=self)
            if 'live_frame' not in queued:
                await client.query(claude_blocks(blocks))
                self.mark_delivered(observation)
                queued.append('live_frame')
