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
                    patch('navgpt.planner.runtimes.codex.runtime_config', return_value={'features': {}}):
                return await asyncio.wait_for(CodexPlannerRuntime().run(ctx, self.sink), 3)
        outcome = asyncio.run(exercise())
        self.assertIsNone(outcome.error)
        self.assertEqual(len([e for e in events if e[0] == 'thread']), 1)
        self.assertEqual([e[1] for e in events if e[0] == 'turn'], ['开始', '等我确认，现在继续'])
        self.assertIn(('steer', '先不要移动'), events)
        self.assertIsNone(self.inbox.poll())
