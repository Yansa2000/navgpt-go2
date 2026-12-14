"""Deterministic event interleavings around Codex steering acknowledgements."""
import asyncio
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, MagicMock

from navgpt.planner.conversation import steer_messages
from navgpt.planner.motion_status import MotionStatusStream


def frame(identity, status='running'):
    return dict(rgb='cG5n', observation_id=identity, motion_active=status == 'running',
                actions=[dict(action_id=1, status=status)])


async def until(predicate):
    async def wait():
        while not predicate():
            await asyncio.sleep(0)
    await asyncio.wait_for(wait(), 1)


class SteeringRaceTests(unittest.IsolatedAsyncioTestCase):
    def stream(self):
        return MotionStatusStream(SimpleNamespace(
            mcp_env={}), MagicMock())



    async def test_failed_text_delivery_preserves_completion(self):
        stream = self.stream()
        stream.accept(frame(1, 'succeeded'))
        turn = SimpleNamespace(steer=AsyncMock(side_effect=RuntimeError('turn state changed')))
        with self.assertRaisesRegex(RuntimeError,'turn state changed'):
            await stream.steer(turn)
        self.assertTrue(stream.pending_results)

    async def test_lock_wait_coalesces_running_and_completed_observations(self):
        stream = self.stream()
        lock = asyncio.Lock()
        await lock.acquire()
        turn = SimpleNamespace(steer=AsyncMock())
        stream.accept(frame(1))
        task = asyncio.create_task(stream.steer(turn, input_lock=lock))
        try:
            await asyncio.sleep(0)
            stream.accept(frame(2, 'succeeded'))
            lock.release()
            await until(lambda: turn.steer.await_count == 1)
            text = turn.steer.call_args.args[0][0].text
            self.assertIn('"status":"succeeded"', text)
            self.assertIn('"status":"succeeded"', text)
            self.assertNotIn('"status":"running"', text)
            self.assertFalse(stream.pending_results)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def test_user_and_action_completion_inputs_share_one_rpc_lock(self):
        stream = self.stream()
        lock = asyncio.Lock()
        entered, release, user_acked = asyncio.Event(), asyncio.Event(), asyncio.Event()
        active, maximum, sources = 0, 0, []
        async def steer(prompt):
            nonlocal active, maximum
            active += 1
            maximum = max(maximum, active)
            sources.append('user' if isinstance(prompt, str) else 'observation')
            if isinstance(prompt, str):
                entered.set()
                await release.wait()
            active -= 1
        message = dict(id='user-message', text='继续任务')
        async def receive():
            if not user_acked.is_set():
                return message
            await asyncio.Future()
        inbox = SimpleNamespace(receive=receive, sink=MagicMock(),
                                acknowledge=lambda _: user_acked.set())
        turn = SimpleNamespace(steer=AsyncMock(side_effect=steer))
        user = asyncio.create_task(steer_messages(turn, inbox, input_lock=lock))
        auto = None
        try:
            await asyncio.wait_for(entered.wait(), 1)
            stream.accept(frame(1, 'succeeded'))
            auto = asyncio.create_task(stream.steer(turn, input_lock=lock))
            await asyncio.sleep(.01)
            self.assertEqual(turn.steer.await_count, 1)
            release.set()
            await until(lambda: turn.steer.await_count == 2)
            self.assertEqual(maximum, 1)
            self.assertEqual(sources, ['user', 'observation'])
            self.assertTrue(user_acked.is_set())
        finally:
            for task in [user, auto]:
                if task:
                    task.cancel()
            await asyncio.gather(*[t for t in [user, auto] if t], return_exceptions=True)
