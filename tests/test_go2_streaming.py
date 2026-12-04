"""Concurrent planning, replacement motion, and bounded image retention."""
import asyncio
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

from tests import test_go2_robot as fixtures
from navgpt.robot.api import Robot
from navgpt.planner.observations import MotionObservationStream


class StreamingRobotTests(unittest.TestCase):
    def setUp(self):
        base = fixtures.RobotTests()
        base.setUp()
        self.addCleanup(base.doCleanups)
        self.c, self.sdk, self.sensors = base.c, base.sdk, base.sensors
        self.c.cfg['action_timeout_s'] = 5
        self.robot = Robot(self.c, self.sensors)
        self.addCleanup(self.robot.close)
        self.robot.call('go2__begin_task', {'task_id': 'task'})

    def wait(self, condition):
        deadline = time.monotonic() + 3
        while not condition() and time.monotonic() < deadline:
            time.sleep(.002)
        self.assertTrue(condition())

    def test_async_receipt_allows_images_and_replacement_during_motion(self):
        first = self.robot.call('go2__start_action', dict(task_id='task', name='navigate_relative',
                                                        arguments=dict(turn_deg=0, distance_m=100)))
        self.assertEqual(first['status'], 'running')
        self.wait(lambda: bool(self.sdk.moves))
        image = self.robot.planner_observation()
        self.assertTrue(image['rgb'])
        self.assertEqual(image['actions'][0]['status'], 'running')
        second = self.robot.call('go2__start_action', dict(task_id='task', name='navigate_relative',
                                                         arguments=dict(turn_deg=0, distance_m=.3)))
        self.wait(lambda: all(a['status'] != 'running' for a in self.robot.actions.values()))
        actions = self.robot.planner_observation()['actions']
        self.assertEqual(actions[0]['status'], 'cancelled', actions)
        self.assertEqual(actions[1]['status'], 'succeeded', actions)
        self.assertGreater(second['action_id'], first['action_id'])
        self.assertNotIn('rgb', json.dumps(actions))
        self.assertFalse(self.c.cancelled.is_set())

    def test_planner_can_stop_a_scan_early_without_revoking_task(self):
        scan = self.robot.call('go2__start_action', dict(task_id='task', name='scan_surroundings',
                                                       arguments=dict(turn_deg=270)))
        self.wait(lambda: bool(self.sdk.moves))
        stop = self.robot.call('go2__start_action', dict(task_id='task', name='navigate_relative',
                                                       arguments=dict(turn_deg=0, distance_m=0)))
        self.wait(lambda: all(a['status'] != 'running' for a in self.robot.actions.values()))
        old = self.robot.actions[scan['action_id']]
        new = self.robot.actions[stop['action_id']]
        self.assertEqual(old['status'], 'cancelled', old)
        self.assertLess(abs(old['result']['actual_turn_deg']), 270)
        self.assertEqual(new['status'], 'succeeded', new)
        self.assertTrue(new['result']['stop_confirmed'])
        self.assertFalse(self.c.cancelled.is_set())
        self.assertFalse(self.c.ended)

    def test_camera_outage_keeps_measured_action_feedback_available(self):
        self.sdk.close()
        self.robot.actions[1] = dict(action_id=1, tool='scan_surroundings', status='succeeded',
                                     result={'actual_turn_deg': 85, 'stop_command_sent': True})
        with self.sensors.lock:
            self.sensors.frame = replace(self.sensors.frame, sampled_monotonic=time.monotonic()-100)
        before = self.sdk.stops
        observation = self.robot.planner_observation()
        self.assertNotIn('rgb', observation)
        self.assertFalse(observation['observation_available'])
        self.assertIn('source age', observation['observation_error'])
        self.assertEqual(observation['actions'][0]['result']['actual_turn_deg'], 85)
        self.assertEqual(before, self.sdk.stops)
        self.assertFalse(self.c.ended)

    def test_async_scan_publishes_completion_without_waiting_for_post_action_image(self):
        with patch.object(self.c, 'execute', return_value={'status': 'succeeded'}) as execute, \
             patch.object(self.robot, 'attach_observation', side_effect=AssertionError('image must not gate completion')):
            receipt = self.robot.call('go2__start_action', dict(task_id='task', name='scan_surroundings',
                                                              arguments={'turn_deg': 90}))
            self.wait(lambda: self.robot.actions[receipt['action_id']]['status'] != 'running')
        self.assertEqual(self.robot.actions[receipt['action_id']]['status'], 'succeeded')
        self.assertIsNone(execute.call_args.kwargs['capture'])

    def test_camera_outage_does_not_queue_a_future_motion_or_end_from_failure_count(self):
        self.sdk.close()
        with self.sensors.lock:
            self.sensors.frame = replace(self.sensors.frame, sampled_monotonic=time.monotonic()-100)
        receipt = self.robot.call('go2__start_action', dict(task_id='task', name='navigate_relative',
                                                          arguments=dict(turn_deg=0, distance_m=1)))
        self.assertEqual(receipt['status'], 'waiting')
        self.assertEqual(len(self.robot.actions), 0)
        self.assertEqual(self.sdk.moves, [])
        for _ in range(6):
            self.robot._navigation_result(dict(status='failed', waiting_for_observation=True))
        self.assertFalse(self.c.ended)
        self.assertEqual(self.robot.navigation_failures, 0)

    def test_confirm_stop_preempts_motion_without_ending_the_task(self):
        self.robot.call('go2__start_action', dict(task_id='task', name='navigate_relative',
                                                 arguments=dict(turn_deg=0, distance_m=100)))
        self.wait(lambda: bool(self.sdk.moves))
        stopped = self.robot.call('go2__confirm_stop', {'task_id': 'task'})
        self.assertTrue(stopped['stop_confirmed'])
        self.wait(lambda: all(a['status'] != 'running' for a in self.robot.actions.values()))
        self.assertFalse(self.c.cancelled.is_set())
        self.assertFalse(self.c.ended)

    def test_window_is_bounded_and_annotation_survives_eviction_and_end(self):
        # Use measured camera/pose timestamps so the annotation has a paired frame.
        time.sleep(.01)
        named = self.robot.call('go2__annotate_node', dict(task_id='task', name='Start'))
        recalled = self.robot.observe_node(named['recorded_place'])
        pinned = recalled['observation_id']
        self.sdk.close()
        for index in range(40):
            with self.sensors.lock:
                self.sensors.frame = replace(self.sensors.frame, sampled_ms=1000 + index)
            self.robot.planner_observation()
        self.assertEqual(len(self.robot.evidence), 16)
        self.assertNotIn(pinned, self.robot.evidence)
        self.assertIn(pinned, self.robot.pinned_evidence)
        self.assertEqual(self.robot.observe_node(0)['rgb'], recalled['rgb'])
        files = list(Path(self.robot.evidence_directory.name).glob('*.png'))
        self.assertLessEqual(len(files), 16 + len(self.robot.pinned_evidence))
        self.assertTrue(self.robot.call('go2__terminate_episode', {'task_id': 'task'})['ended'])
        self.assertEqual(len(self.robot.evidence), 0)
        self.assertTrue(self.robot.places.path)
        self.assertTrue(self.robot.observe_node(0)['rgb'])

    def test_automatic_turn_frame_survives_window_end_and_next_instruction(self):
        self.sdk.close()
        now = time.monotonic()
        pose = self.sensors.pose
        # A measured right-angle path produces an unnamed automatic turn.
        path = [replace(pose, x=x, y=y, received=now-3+i)
                for i, (x, y) in enumerate(((0, 0), (3, 0), (3, 1), (3, 1.2)))]
        with self.robot.places.lock:
            self.robot.places.path = path
            self.robot.places.last_sample = path[-1]
            self.robot.places.monitor_revision += 1
        with self.sensors.lock:
            self.sensors.pose = path[-1]
            self.sensors.history.clear()
            self.sensors.history.append(path[-1])
            self.sensors.frame = replace(self.sensors.frame, sampled_monotonic=now)
        first = self.robot.observe_forward(require_pose=True)
        self.assertEqual(first['node_id'], 1)
        turn = self.robot.places.listing()['places'][1]
        self.assertEqual(turn['kind'], 'turn')
        self.assertIsNone(turn['name'])
        index = first['observation_id']
        self.robot.places.associate(dict(x=3, y=1, frame_id=pose.frame_id), 999)
        self.assertEqual(self.robot.places.evidence(1)[1], index)
        for i in range(40):
            with self.sensors.lock:
                self.sensors.frame = replace(self.sensors.frame, sampled_ms=2000+i)
            self.robot.observe_forward()
        self.assertNotIn(index, self.robot.evidence)
        self.assertIn(index, self.robot.pinned_evidence)
        self.assertEqual(self.robot.observe_node(1)['observation_id'], index)
        self.assertEqual(len(self.robot.pinned_evidence), 1)
        image = Path(self.robot.evidence_directory.name) / f'{index}.png'
        self.robot.clear_recent_frames()
        self.assertEqual(self.robot.monitor_keyframe('task', index), image.read_bytes())
        self.assertTrue(self.robot.call('go2__terminate_episode', {'task_id': 'task'})['ended'])
        self.assertEqual(self.robot.observe_node(1)['observation_id'], index)
        with patch.object(self.sdk, 'rearm', create=True), \
             patch.object(self.sdk, 'takeover', threading.Event(), create=True):
            self.robot.call('go2__resume_task', dict(task_id='task', new_task_id='next'))
        self.assertTrue(image.exists())
        self.assertIn(index, self.robot.pinned_evidence)
        self.assertEqual(self.robot.observe_node(1)['observation_id'], index)
        self.assertEqual(self.robot.monitor_keyframe('next', index), image.read_bytes())
        with self.assertRaisesRegex(ValueError, 'ownership'):
            self.robot.monitor_keyframe('task', index)

    def test_qwen_infers_and_replaces_a_still_running_action(self):
        import contextlib
        import httpx
        from mcp.types import CallToolResult, TextContent
        from navgpt.planner.config import RunConfig
        from navgpt.planner.runner import EpisodeContext, EventSink
        from navgpt.planner.runtimes import openai_compatible as runtime
        robot, seen = self.robot, []
        class Session:
            def __init__(self, *args, **kwargs): pass
            async def __aenter__(self): return self
            async def __aexit__(self, *args): pass
            async def initialize(self): pass
            async def list_tools(self):
                return SimpleNamespace(tools=[SimpleNamespace(name=name, description='', inputSchema={})
                    for name in ('navigate_relative', 'terminate_episode')])
            async def call_tool(self, name, arguments, **kwargs):
                if name == 'navigate_relative':
                    result = robot.call('go2__start_action', dict(task_id='task', name=name, arguments=arguments))
                else:
                    result = robot.call('go2__terminate_episode', dict(task_id='task'))
                return CallToolResult(content=[TextContent(type='text', text=json.dumps(result))])
        @contextlib.asynccontextmanager
        async def stdio(*args): yield None, None
        async def handler(request):
            await asyncio.sleep(.04)  # Simulate model latency concurrently with physical execution.
            body = json.loads(request.content)
            seen.append(body)
            image_count = sum(block.get('type') == 'image_url'
                              for message in body['messages']
                              if isinstance(message.get('content'), list)
                              for block in message['content'])
            self.assertEqual(image_count, 1)
            index = len(seen)
            if index == 2:
                self.assertTrue(any(a['status'] == 'running' for a in robot.actions.values()))
                self.assertTrue(self.sdk.moves)
            call = None
            if index <= 2:
                call = dict(id=str(index), type='function', function=dict(name='navigate_relative',
                    arguments=json.dumps(dict(turn_deg=0, distance_m=100 if index == 1 else .3))))
            elif any(a['status'] == 'running' for a in robot.actions.values()):
                pass
            elif not self.c.ended:
                call = dict(id=str(index), type='function', function=dict(name='terminate_episode', arguments='{}'))
            message = dict(role='assistant', content='监测运动反馈。')
            if call: message['tool_calls'] = [call]
            return httpx.Response(200, json={'choices': [{'message': message, 'finish_reason': 'tool_calls' if call else 'stop'}]})
        actual_client = httpx.AsyncClient
        def client(**kwargs): return actual_client(**kwargs, transport=httpx.MockTransport(handler))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sink = EventSink(root / 'task.jsonl')
            self.addCleanup(sink.close)
            cfg = RunConfig(platform='go2', planner_runtime='openai_compatible', base_url='http://model',
                            max_budget_usd=None, max_turns=12, go2_planner_history_images=1)
            adapter = runtime.OpenAICompatiblePlannerRuntime()
            adapter.prepare(cfg)
            ctx = EpisodeContext('Navigate using current images and action feedback.', 'Begin', 'qwen', 12,
                None, {}, None, [], dict(NAVGPT_CONDITION='go2', NAVGPT_GO2_ASYNC_ACTIONS='1',
                                        NAVGPT_GO2_OBSERVATION_HZ='50'), root, 10)
            async def run():
                with patch('mcp.ClientSession', Session), patch('mcp.client.stdio.stdio_client', stdio), \
                     patch.object(runtime, 'expected_tools', return_value=['navigate_relative', 'terminate_episode']), \
                     patch.object(runtime.httpx, 'AsyncClient', side_effect=client), \
                     patch('navgpt.planner.observations._capture', side_effect=lambda _: robot.planner_observation()):
                    return await asyncio.wait_for(adapter.run(ctx, sink), 4)
            result = asyncio.run(run())
            self.assertIsNone(result.error, result)
            self.assertTrue(self.c.ended)
            self.assertEqual(robot.actions[1]['status'], 'cancelled')
            self.assertEqual(robot.actions[2]['status'], 'succeeded')
            self.assertGreaterEqual(len(seen), 3)


class StreamMailboxTests(unittest.IsolatedAsyncioTestCase):
    async def test_sampling_runs_while_inference_waits_and_mailbox_does_not_grow(self):
        ctx = SimpleNamespace(mcp_env={'NAVGPT_CONDITION': 'go2', 'NAVGPT_GO2_ASYNC_ACTIONS': '1',
                                      'NAVGPT_GO2_OBSERVATION_HZ': '100'}, timeout=10)
        sink = MagicMock()
        sequence = [0]
        def capture(_):
            sequence[0] += 1
            return dict(rgb='cG5n', observation_id=sequence[0], actions=[dict(action_id=1, status='running')])
        with patch('navgpt.planner.observations._capture', side_effect=capture):
            async with MotionObservationStream(ctx, sink) as stream:
                await asyncio.sleep(.06)  # A model request need not finish for camera delivery to continue.
                self.assertGreaterEqual(sequence[0], 3)
                self.assertEqual(stream.queue.qsize(), 1)
                latest = await stream.next_frame()
                # A capture may be in flight; compare with the latest published
                # frame rather than a counter already incremented by its thread.
                self.assertEqual(latest['observation_id'], stream.latest['observation_id'])
                self.assertTrue(stream.active)

    async def test_codex_receives_live_multimodal_input_and_claude_backpressure_is_bounded(self):
        ctx = SimpleNamespace(mcp_env={'NAVGPT_GO2_OBSERVATION_MIN_INTERVAL_S': '0'}, timeout=10)
        stream = MotionObservationStream(ctx, MagicMock())
        sent = []
        arrived = asyncio.Event()
        class Turn:
            async def steer(self, blocks):
                sent.append(blocks)
                arrived.set()
        stream.accept(dict(rgb='cG5n', actions=[dict(action_id=1, status='running')]))
        delivery = asyncio.create_task(stream.steer(Turn()))
        try:
            await asyncio.wait_for(arrived.wait(), 1)
            self.assertTrue(sent[0][1].url.startswith('data:image/png;base64,'))
        finally:
            delivery.cancel()
            await asyncio.gather(delivery, return_exceptions=True)
        queued, queries = [], []
        class Client:
            async def query(self, messages):
                queries.extend([message async for message in messages])
        delivery = asyncio.create_task(stream.query(Client(), queued))
        try:
            for index in range(3):
                stream.accept(dict(rgb='cG5n', observation_id=index,
                                   actions=[dict(action_id=1, status='running')]))
                await asyncio.sleep(.01)
            self.assertEqual(len(queries), 1)
            self.assertEqual(queued, ['live_frame'])
            self.assertEqual(queries[0]['message']['content'][1]['type'], 'image')
        finally:
            delivery.cancel()
            await asyncio.gather(delivery, return_exceptions=True)

    async def test_completed_action_feedback_is_not_lost_to_live_delivery(self):
        ctx = SimpleNamespace(mcp_env={}, timeout=10)
        sink = MagicMock()
        stream = MotionObservationStream(ctx, sink)
        stream.mark_running([json.dumps(dict(status='running', action_id=3))])
        completed = dict(rgb='cG5n', actions=[dict(action_id=3, status='succeeded', result={'actual_distance_m': .3})])
        stream.accept(completed)
        self.assertFalse(stream.active)
        self.assertTrue(stream.pending_results)
        stream.accept(completed)
        self.assertEqual(sink.emit.call_count, 1)
