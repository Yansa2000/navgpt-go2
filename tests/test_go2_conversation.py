"""User messages remain in one Go2 conversation; the model decides their meaning."""
import asyncio
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from navgpt.planner.conversation import ConversationInbox, submit_message, steer_messages
from navgpt.planner.runner import EpisodeContext, EventSink


class ConversationTests(unittest.TestCase):
    def test_codex_keeps_same_task_open_until_camera_recovers(self):
        from navgpt.planner.runtimes.codex import CodexPlannerRuntime
        from navgpt.planner.runner import expected_tools
        healthy, prompts = [False], []
        sink = self.sink
        def event(method, payload):
            return SimpleNamespace(method=method, payload=SimpleNamespace(params=payload))
        class Turn:
            async def steer(self, blocks):
                pass
            async def interrupt(self):
                pass
            async def stream(self):
                if len(prompts) == 1:
                    asyncio.get_running_loop().call_later(.03, lambda: healthy.__setitem__(0, True))
                    yield event('item/completed', {'item': {'type': 'agentMessage', 'text': '原地等待画面恢复。'}})
                else:
                    sink.last_step_result = {'ended': True, 'episode_over': True}
                yield event('turn/completed', {'turn': {'status': 'completed'}})
        class Thread:
            id = 'same-camera-task'
            async def turn(self, prompt, **kwargs):
                prompts.append(prompt)
                if len(prompts) > 1:
                    self_outer.assertTrue(healthy[0])
                return Turn()
        class Client:
            def __init__(self, *args):
                self._client = SimpleNamespace(request=AsyncMock(return_value=SimpleNamespace(
                    data=[SimpleNamespace(name='env', tools={name: {} for name in expected_tools('go2')})])))
            async def __aenter__(self): return self
            async def __aexit__(self, *args): pass
            async def thread_start(self, **kwargs): return Thread()
        def capture(_):
            return (dict(rgb='cG5n', actions=[]) if healthy[0] else
                    dict(observation_available=False, observation_error='RGB-D stale', actions=[]))
        self_outer = self
        ctx = EpisodeContext('system', '开始', 'test', None, None, {}, None, [],
                             {'NAVGPT_CONDITION': 'go2', 'NAVGPT_GO2_ASYNC_ACTIONS': '1',
                              'NAVGPT_GO2_OBSERVATION_HZ': '100'}, self.root, 30, self.inbox)
        async def exercise():
            with patch('openai_codex.AsyncCodex', Client), \
                 patch('navgpt.planner.runtimes.codex.runtime_config', return_value={'features': {}}), \
                 patch('navgpt.planner.observations._capture', side_effect=capture), \
                 patch('navgpt.planner.observations.confirm_wait_stop', new_callable=AsyncMock) as stop:
                result = await asyncio.wait_for(CodexPlannerRuntime().run(ctx, sink), 3)
                stop.assert_awaited_once()
                return result
        result = asyncio.run(exercise())
        self.assertIsNone(result.error)
        self.assertEqual(len(prompts), 2)
        self.assertEqual(len(prompts[0]), 1)
        self.assertEqual(len(prompts[1]), 2)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.meta = dict(instruction_running=True, conversation_enabled=True, instruction_round=0)
        self.write_meta()
        self.sink = EventSink(self.root / 'task.jsonl')
        self.addCleanup(self.sink.close)
        self.inbox = ConversationInbox(self.root, 0, self.sink, self.meta)

    def write_meta(self):
        (self.root / 'task.json').write_text(json.dumps(self.meta))

    def send(self, text, identity=None):
        return submit_message(self.root, text, 0, identity)

    def test_user_reply_starts_another_planner_response(self):
        self.sink.emit('assistant_text', {'text': '要去哪个门？'})
        self.assertEqual(self.sink.planner_turns.count, 1)
        self.send('左边的门')
        self.inbox.acknowledge(self.inbox.poll())
        self.sink.emit('assistant_text', {'text': '好的，去左边。'})
        self.assertEqual(self.sink.planner_turns.count, 2)

    def test_queue_order_acknowledgment_and_idempotent_retries(self):
        first = self.send('走左边', 'a' * 32)
        second = self.send('先等一下')
        self.assertEqual(self.send('走左边', first), first)
        with self.assertRaises(FileExistsError):
            self.send('不同的文本', first)
        message = self.inbox.poll()
        self.assertEqual(message['id'], first)
        self.inbox.acknowledge(message)
        self.assertEqual(self.inbox.poll()['id'], second)
        self.inbox.acknowledge(self.inbox.poll())
        self.assertIsNone(self.inbox.poll())
        self.assertEqual([json.loads(line)['text'] for line in (self.root / 'task.jsonl').read_text().splitlines()],
                         ['走左边', '先等一下'])

    def test_rejects_invalid_finished_and_stale_round_messages(self):
        for text in ('', ' ' * 3, 'x' * 4001, None):
            with self.subTest(text=str(text)[:10]), self.assertRaises(ValueError):
                self.send(text)
        with self.assertRaises(FileExistsError):
            submit_message(self.root, '消息', 1)
        self.meta['instruction_running'] = False
        self.write_meta()
        with self.assertRaises(FileExistsError):
            self.send('消息')

    def test_waiting_reply_and_steering_completion_race(self):
        async def exercise():
            waiting = asyncio.create_task(self.inbox.receive(waiting=True))
            await asyncio.sleep(0)
            self.assertTrue(json.loads((self.root / 'task.json').read_text())['awaiting_user'])
            self.send('是左边的门')
            message = await asyncio.wait_for(waiting, .5)
            self.inbox.acknowledge(message)
            self.assertFalse(self.meta['awaiting_user'])
            self.send('任务改为回起点')
            turn = SimpleNamespace(steer=AsyncMock(side_effect=RuntimeError('turn completed')))
            await steer_messages(turn, self.inbox)
            self.assertEqual(self.inbox.poll()['text'], '任务改为回起点')
            turn.steer = AsyncMock()
            delivery = asyncio.create_task(steer_messages(turn, self.inbox))
            for _ in range(20):
                if self.inbox.poll() is None:
                    break
                await asyncio.sleep(.01)
            self.assertIsNone(self.inbox.poll())
            turn.steer.assert_awaited_once_with('任务改为回起点')
            delivery.cancel()
            await asyncio.gather(delivery, return_exceptions=True)
        asyncio.run(exercise())

    def test_codex_continues_same_thread_after_question_and_receives_active_message(self):
        from navgpt.planner.runtimes.codex import CodexPlannerRuntime
        from navgpt.planner.runner import expected_tools
        events = []
        self.send('先不要移动')
        sink, inbox = self.sink, self.inbox

        def event(method, payload):
            return SimpleNamespace(method=method, payload=SimpleNamespace(params=payload))

        class Turn:
            async def steer(self, text):
                events.append(('steer', text))
            async def interrupt(self):
                pass
            async def stream(self):
                if len([e for e in events if e[0] == 'turn']) == 1:
                    # Give the active steering task time to deliver its message.
                    for _ in range(30):
                        if any(e[0] == 'steer' for e in events):
                            break
                        await asyncio.sleep(.01)
                    yield event('item/completed', {'item': {'type': 'agentMessage', 'text': '要等到什么时候？'}})
                    submit_message(inbox.directory, '等我确认，现在继续', 0)
                else:
                    sink.last_step_result = {'ended': True, 'episode_over': True}
                    yield event('item/completed', {'item': {'type': 'agentMessage', 'text': '已完成'}})
                yield event('turn/completed', {'turn': {'status': 'completed'}})

        class Thread:
            id = 'same-thread'
            async def turn(self, prompt, **kwargs):
                events.append(('turn', prompt))
                return Turn()

        class Client:
            def __init__(self, *args):
                self._client = SimpleNamespace(request=AsyncMock(return_value=SimpleNamespace(
                    data=[SimpleNamespace(name='env', tools={name: {} for name in expected_tools('go2')})])))
            async def __aenter__(self):
                return self
            async def __aexit__(self, *args):
                pass
            async def thread_start(self, **kwargs):
                events.append(('thread', kwargs))
                return Thread()

        ctx = EpisodeContext('system', '开始', 'test', None, None, {}, None, [],
                             {'NAVGPT_CONDITION': 'go2'}, self.root, 30, self.inbox)
        async def exercise():
            with patch('openai_codex.AsyncCodex', Client), \
                    patch('navgpt.planner.runtimes.codex.runtime_config', return_value={'features': {}}), \
                    patch('navgpt.planner.observations._capture', return_value={'rgb': 'cG5n', 'historical': False, 'pose': {'x': 0}}), \
                    patch('navgpt.planner.observations.confirm_wait_stop', new=AsyncMock()):
                return await asyncio.wait_for(CodexPlannerRuntime().run(ctx, self.sink), 3)
        outcome = asyncio.run(exercise())
        self.assertIsNone(outcome.error)
        self.assertEqual(len([e for e in events if e[0] == 'thread']), 1)
        turns = [e[1] for e in events if e[0] == 'turn']
        self.assertEqual([prompt[0].text.split('\n')[0] for prompt in turns], ['开始', '等我确认，现在继续'])
        self.assertTrue(all(prompt[1].url.startswith('data:image/png;base64,') for prompt in turns))
        steering = [e[1] for e in events if e[0] == 'steer']
        self.assertTrue(any(prompt[0].text.startswith('先不要移动') for prompt in steering))
        self.assertTrue(all(prompt[1].url.startswith('data:image/png;base64,') for prompt in steering))
        self.assertIsNone(self.inbox.poll())

    def test_claude_keeps_client_open_for_question_and_answer(self):
        from claude_agent_sdk import AssistantMessage, ResultMessage, TextBlock
        from navgpt.planner.runtimes.claude import ClaudePlannerRuntime
        prompts = []
        sink, inbox = self.sink, self.inbox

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
                prompts.append(prompt)
            async def receive_response(self):
                if len(prompts) == 1:
                    yield AssistantMessage(content=[TextBlock(text='你指的是左边的门吗？')], model='test')
                    submit_message(inbox.directory, '是的', 0)
                else:
                    sink.last_step_result = {'ended': True, 'episode_over': True}
                yield ResultMessage(subtype='success', duration_ms=1, duration_api_ms=1,
                                    is_error=False, num_turns=1, session_id='same-session')

        ctx = EpisodeContext('system', '开始', 'test', None, None, {}, None, [], {}, self.root, 30, self.inbox)
        adapter = ClaudePlannerRuntime()
        async def exercise():
            with patch('claude_agent_sdk.ClaudeSDKClient', Client), patch.object(adapter, '_options', return_value=None):
                return await asyncio.wait_for(adapter.run(ctx, self.sink), 3)
        self.assertIsNone(asyncio.run(exercise()).error)
        self.assertEqual(prompts, ['开始', '是的'])
        self.assertIsNone(self.inbox.poll())

    def test_openai_question_and_active_input_preserve_history_and_withhold_old_action(self):
        import contextlib
        import httpx
        from mcp.types import CallToolResult, TextContent
        from navgpt.planner.config import RunConfig
        from navgpt.planner.runtimes import openai_compatible as runtime

        for mode in ('question', 'during_inference'):
            with self.subTest(mode=mode):
                requests, actions = [], []
                inbox = self.inbox
                class Session:
                    def __init__(self, *args, **kwargs):
                        pass
                    async def __aenter__(self):
                        return self
                    async def __aexit__(self, *args):
                        pass
                    async def initialize(self):
                        pass
                    async def list_tools(self):
                        return SimpleNamespace(tools=[SimpleNamespace(name=name, description='', inputSchema={})
                                                      for name in ('navigate_relative', 'terminate_episode')])
                    async def call_tool(self, name, arguments, **kwargs):
                        actions.append(name)
                        return CallToolResult(content=[TextContent(type='text', text=json.dumps(
                            {'ended': True, 'stop_confirmed': True}))])

                @contextlib.asynccontextmanager
                async def stdio(*args):
                    yield None, None

                async def handler(request):
                    body = json.loads(request.content)
                    requests.append(body)
                    if len(requests) == 1:
                        submit_message(inbox.directory, '取消任务', 0)
                        message = {'role': 'assistant', 'content': '要去哪个门？'}
                        if mode == 'during_inference':
                            message['tool_calls'] = [dict(id='old', type='function', function=dict(
                                name='navigate_relative', arguments='{"turn_deg":0,"distance_m":1}'))]
                    elif len(requests) == 2:
                        self.assertTrue(any(m.get('content') == '取消任务' for m in body['messages']))
                        self.assertEqual(body['messages'][-1]['content'][1]['type'], 'image_url')
                        self.assertTrue(any(m.get('role') == 'assistant' for m in body['messages']))
                        message = dict(role='assistant', content='好的，停止任务。', tool_calls=[dict(
                            id='stop', type='function', function=dict(name='terminate_episode', arguments='{}'))])
                    else:
                        message = dict(role='assistant', content='任务已停止')
                    return httpx.Response(200, json={'choices': [{'message': message, 'finish_reason': 'stop'}]})

                client = httpx.AsyncClient
                def create_client(**kwargs):
                    return client(**kwargs, transport=httpx.MockTransport(handler))

                cfg = RunConfig(platform='go2', planner_runtime='openai_compatible', max_budget_usd=None)
                adapter = runtime.OpenAICompatiblePlannerRuntime()
                adapter.prepare(cfg)
                ctx = EpisodeContext('system', '开始', 'test', 8, None, {}, None, [],
                                     {'NAVGPT_CONDITION': 'go2'}, self.root, 30, inbox)
                self.sink.last_step_result = None
                async def exercise():
                    with patch('mcp.ClientSession', Session), patch('mcp.client.stdio.stdio_client', stdio), \
                            patch.object(runtime, 'expected_tools', return_value=['navigate_relative', 'terminate_episode']), \
                            patch.object(runtime.httpx, 'AsyncClient', side_effect=create_client), \
                            patch('navgpt.planner.observations._capture', return_value={'rgb': 'cG5n', 'historical': False}), \
                            patch('navgpt.planner.observations.confirm_wait_stop', new=AsyncMock()):
                        return await asyncio.wait_for(adapter.run(ctx, self.sink), 3)
                outcome = asyncio.run(exercise())
                self.assertIsNone(outcome.error)
                self.assertEqual(actions, ['terminate_episode'])
                self.assertEqual(len(requests), 3)
                self.assertEqual(requests[0]['messages'][-1]['content'][1]['type'], 'image_url')
                self.assertIsNone(inbox.poll())
