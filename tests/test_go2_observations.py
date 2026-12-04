"""Automatic images at backend input boundaries, without a Planner look tool."""
import asyncio
import base64
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from navgpt.planner.observations import prompt_blocks, codex_prompt, claude_prompt, confirm_wait_stop, MotionObservationStream
from navgpt.planner.observation_payload import observation_summary


class AutomaticObservationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.ctx = SimpleNamespace(mcp_env={'NAVGPT_CONDITION': 'go2',
            'NAVGPT_SERVER_URL': 'http://robot', 'NAVGPT_ROBOT_TASK_ID': 'owned'}, timeout=660)
        self.sink = MagicMock()
        self.observation = dict(rgb=base64.b64encode(b'png-data').decode(), historical=False,
                                sampled_monotonic=123, pose=dict(x=1, y=2, yaw=0, frame_id='odom'))

    def response(self, out):
        response = MagicMock()
        response.json.return_value = {'outputs': out}
        return response

    async def test_initial_image_records_metadata_without_logging_base64(self):
        with tempfile.TemporaryDirectory() as directory:
            self.ctx.mcp_env['NAVGPT_LIVE_DIR'] = directory
            with patch('navgpt.planner.observations.requests.post', return_value=self.response(self.observation)) as post:
                blocks = await prompt_blocks(self.ctx, 'Begin', self.sink)
            self.assertTrue(blocks[0]['text'].startswith('Begin'))
            self.assertEqual(blocks[1]['image_url']['url'], 'data:image/png;base64,' + self.observation['rgb'])
            self.assertEqual(post.call_args.kwargs['json'], {'inputs': {'task_id': 'owned'}})
            self.assertLessEqual(post.call_args.kwargs['timeout'], 10)
            kind, record = self.sink.emit.call_args.args
            self.assertEqual(kind, 'automatic_observation')
            self.assertNotIn('rgb', record)
            self.assertNotIn('file', record)
            self.assertEqual(list(Path(directory).iterdir()), [])

    async def test_codex_and_claude_receive_images_with_new_text(self):
        with patch('navgpt.planner.observations.requests.post', return_value=self.response(self.observation)):
            codex = await codex_prompt(self.ctx, 'New goal', self.sink)
            claude = await claude_prompt(self.ctx, 'New goal', self.sink)
            message = [message async for message in claude][0]
        self.assertTrue(codex[0].text.startswith('New goal'))
        self.assertTrue(codex[1].url.startswith('data:image/png;base64,'))
        self.assertEqual(message['message']['content'][1]['source']['data'], self.observation['rgb'])
        self.assertEqual(message['message']['content'][1]['type'], 'image')

    async def test_missing_or_historical_images_do_not_start_blind_inference(self):
        for bad in ({'status': 'cancelled'}, dict(self.observation, historical=True)):
            with patch('navgpt.planner.observations.requests.post', return_value=self.response(bad)):
                with self.assertRaisesRegex(RuntimeError, 'fresh current'):
                    await prompt_blocks(self.ctx, 'Begin', self.sink)

    async def test_driver_confirms_stop_before_wait_and_rejects_failed_stop(self):
        for confirmed in (True, False):
            with patch('navgpt.planner.observations.requests.post',
                       return_value=self.response(dict(stop_confirmed=confirmed, reason=None))) as post:
                if confirmed:
                    await confirm_wait_stop(self.ctx, self.sink)
                else:
                    with self.assertRaisesRegex(RuntimeError, 'Stop was not confirmed'):
                        await confirm_wait_stop(self.ctx, self.sink)
                self.assertTrue(post.call_args.args[0].endswith('/call/go2__confirm_stop'))

    async def test_simulation_inputs_remain_text_without_robot_requests(self):
        self.ctx.mcp_env = {'NAVGPT_CONDITION': 'planner_basic'}
        with patch('navgpt.planner.observations.requests.post') as post:
            self.assertEqual(await prompt_blocks(self.ctx, 'Begin', self.sink), 'Begin')
            await confirm_wait_stop(self.ctx, self.sink)
            post.assert_not_called()

    async def test_memory_tool_delivers_distinct_historical_and_current_images(self):
        import json
        from navgpt.planner.tools.go2_tools import register
        tools, calls = {}, []
        class Registry:
            def tool(self, **_):
                def register_tool(fn):
                    tools[fn.__name__] = fn
                    return fn
                return register_tool
        def call(name, inputs):
            calls.append(name)
            if name == 'go2__observe_node':
                return dict(self.observation, historical=True, node_id=0)
            self.assertEqual(name, 'go2__planner_observation')
            return self.observation
        register(Registry(), call, lambda _: None, lambda *args: None)
        content = await tools['observe_node'](place=0)
        metadata = json.loads(content[0])
        self.assertTrue(metadata['historical'])
        self.assertFalse(metadata['observation']['historical'])
        self.assertIn('历史地点图', content[1])
        self.assertIn('当前前向图', content[3])
        self.assertEqual(calls, ['go2__observe_node', 'go2__planner_observation'])
        self.assertNotIn('observe_forward', tools)

    async def test_action_image_is_reused_without_second_camera_read(self):
        from navgpt.planner.tools.go2_tools import register
        tools, calls = {}, []
        class Registry:
            def tool(self, **_):
                def register_tool(fn):
                    tools[fn.__name__] = fn
                    return fn
                return register_tool
        def call(name, inputs):
            calls.append(name)
            return dict(status='succeeded', observation=self.observation)
        register(Registry(), call, lambda _: None, lambda *args: None)
        content = await tools['navigate_relative'](turn_deg=0, distance_m=.2)
        self.assertEqual(calls, ['go2__navigate_relative'])
        self.assertEqual(len(content), 2)


class LiveObservationDeliveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_return_feedback_distinguishes_planned_and_executed_paths(self):
        result = dict(status='partial', planned_trajectory=[[0, 0], [1, 0], [1, 1]],
                      trajectory=[[0, 0], [.5, 0]], target_xy=[1, 1], next_waypoint=[1, 0],
                      reason='no forward progress', route=[2, 0])
        small = observation_summary(dict(actions=[dict(action_id=1, tool='navigate_to_node',
                                                        status='partial', result=result)]))
        feedback = small['actions'][0]['result']
        self.assertEqual(feedback['planned_trajectory'][-1], [1, 1])
        self.assertEqual(feedback['trajectory'][-1], [.5, 0])
        self.assertEqual(feedback['next_waypoint'], [1, 0])
        self.assertEqual(feedback['route'], [2, 0])

    async def test_camera_outage_is_polled_until_recovery_and_stops_only_once(self):
        ctx = SimpleNamespace(mcp_env={'NAVGPT_CONDITION': 'go2', 'NAVGPT_GO2_ASYNC_ACTIONS': '1',
                                      'NAVGPT_GO2_OBSERVATION_HZ': '100'})
        sink, recovered = MagicMock(), asyncio.Event()
        sink.emit.side_effect = lambda kind, data: recovered.set() if kind == 'observation_recovered' else None
        samples = [dict(observation_available=False, observation_error='RGB-D stale', actions=[]),
                   dict(observation_available=False, observation_error='RGB-D stale',
                        actions=[dict(action_id=1, status='failed', result={'reason': 'feedback recovery timeout'})]),
                   dict(rgb='cG5n', observation_id=2, actions=[])]
        def capture(_):
            return samples.pop(0) if len(samples) > 1 else samples[0]
        with patch('navgpt.planner.observations._capture', side_effect=capture), \
             patch('navgpt.planner.observations.confirm_wait_stop', new_callable=AsyncMock) as stop:
            async with MotionObservationStream(ctx, sink) as stream:
                await asyncio.wait_for(recovered.wait(), 2)
                self.assertFalse(stream.waiting_for_frame)
                self.assertIsNone(stream.error)
                self.assertFalse(stream.task.done())
                self.assertEqual(stream.actions_for(stream.latest)[0]['action_id'], 1)
                stop.assert_awaited_once()

    async def test_outage_notice_is_text_only_once_then_fresh_frame_resumes_delivery(self):
        stream = MotionObservationStream(SimpleNamespace(mcp_env={}), MagicMock())
        turn = SimpleNamespace(steer=AsyncMock())
        delivery = asyncio.create_task(stream.steer(turn))
        outage = dict(observation_available=False, observation_error='RGB-D stale', actions=[])
        try:
            stream.accept(outage)
            await asyncio.sleep(0)
            turn.steer.assert_awaited_once()
            self.assertEqual(len(turn.steer.call_args.args[0]), 1)
            self.assertIn('keep the task open', turn.steer.call_args.args[0][0].text)
            stream.accept(outage)
            await asyncio.sleep(0)
            turn.steer.assert_awaited_once()
            stream.accept(dict(rgb='cG5n', observation_id=3, actions=[]))
            await asyncio.sleep(0)
            self.assertEqual(turn.steer.await_count, 2)
            self.assertEqual(len(turn.steer.call_args.args[0]), 2)
        finally:
            delivery.cancel()
            await asyncio.gather(delivery, return_exceptions=True)

    async def test_user_message_is_received_while_waiting_for_camera(self):
        inbox = SimpleNamespace(receive=AsyncMock(return_value={'text': '取消巡逻'}))
        stream = MotionObservationStream(SimpleNamespace(mcp_env={}, user_messages=inbox), MagicMock())
        stream.accept(dict(observation_error='RGB-D stale'))
        message = await asyncio.wait_for(stream.wait_for_recovery_or_message(), 1)
        self.assertEqual(message['text'], '取消巡逻')
        self.assertTrue(stream.waiting_for_frame)

    async def test_capture_transport_timeout_is_recoverable_but_ownership_error_is_not(self):
        from navgpt.planner.observations import _capture, requests
        ctx = SimpleNamespace(mcp_env={'NAVGPT_SERVER_URL': 'http://robot',
                                      'NAVGPT_ROBOT_TASK_ID': 'owned'}, timeout=10)
        with patch('navgpt.planner.observations.requests.post', side_effect=requests.Timeout('read timed out')):
            self.assertFalse(_capture(ctx)['observation_available'])
        response = MagicMock(status_code=403)
        with patch('navgpt.planner.observations.requests.post',
                   side_effect=requests.HTTPError('ownership required', response=response)):
            with self.assertRaises(requests.HTTPError):
                _capture(ctx)

    async def test_compact_payload_keeps_navigation_evidence_without_camera_telemetry(self):
        action = dict(action_id=7, tool='navigate_relative', status='partial',
                      started_monotonic=123, inputs={'distance_m': 1},
                      result=dict(reason='blocked', actual_distance_m=.3123456789,
                                  stop_confirmed=False, stop_command_sent=True,
                                  final_pose={'x': .3123456789, 'yaw': 0, 'received': 123},
                                  frames=[{'intrinsics': {'fx': 400}}] * 16,
                                  trajectory=[[i, 0] for i in range(200)]))
        observation = dict(rgb='cG5n', observation_id=20, pose={'x': .3123456789, 'yaw': 0},
                           pose_pairing='interpolated', pose_pair_max_error_s=.02,
                           intrinsics={'fx': 400}, camera_to_body=[[1, 0, 0, 0]] * 4,
                           actions=[action], at_start=True, start_distance_m=.3,
                           stop={'stop_confirmed': False}, sensor_error='stale depth')
        small = observation_summary(observation)
        result = small['actions'][0]['result']
        self.assertEqual(result['reason'], 'blocked')
        self.assertFalse(result['stop_confirmed'])
        self.assertEqual(result['actual_distance_m'], .3123)
        self.assertEqual(small['sensor_error'], 'stale depth')
        self.assertEqual(small['pose_pairing'], 'interpolated')
        self.assertTrue(small['at_start'])
        self.assertNotIn('intrinsics', small)
        self.assertNotIn('frames', result)
        self.assertNotIn('trajectory', result)
        self.assertLess(len(json.dumps(small)), len(json.dumps(observation)) / 3)
        self.assertIn('frames', action['result'])  # Full journal data is untouched.

    async def test_undelivered_result_survives_service_eviction_and_is_sent_once(self):
        ctx = SimpleNamespace(mcp_env={'NAVGPT_CONDITION': 'go2'})
        stream = MotionObservationStream(ctx, MagicMock())
        ctx.observation_stream = stream
        stream.task = object()
        stream.accept(dict(rgb='cG5n', actions=[dict(action_id=1, status='failed', result={'reason': 'blocked'})]))
        stream.accept(dict(rgb='cG5n', observation_id=2, actions=[]))
        first = await prompt_blocks(ctx, 'Continue', MagicMock())
        data = json.loads(first[0]['text'].split('\n')[-1])
        self.assertEqual(data['actions'][0]['result']['reason'], 'blocked')
        self.assertFalse(stream.pending_results)
        second = await prompt_blocks(ctx, 'Continue', MagicMock())
        self.assertNotIn('actions', json.loads(second[0]['text'].split('\n')[-1]))

    async def test_throttle_waits_for_response_and_interval_but_not_new_results(self):
        stream = MotionObservationStream(SimpleNamespace(mcp_env={}), MagicMock())
        running = dict(rgb='cG5n', observation_id=1, actions=[dict(action_id=1, status='running')])
        stream.accept(running)
        with patch('navgpt.planner.observations.time.monotonic', return_value=10):
            stream.mark_delivered(running)
        newer = dict(running, observation_id=2)
        with patch('navgpt.planner.observations.time.monotonic', return_value=11):
            self.assertFalse(stream.should_deliver(newer, codex=True))
        with patch('navgpt.planner.observations.time.monotonic', return_value=13):
            self.assertTrue(stream.should_deliver(newer, codex=True))
            stream.response_ready = False
            self.assertFalse(stream.should_deliver(newer, codex=True))
            stream.response_finished()
            self.assertTrue(stream.should_deliver(newer, codex=True))
            self.assertFalse(stream.should_deliver(running, codex=True))
        stream.response_ready = False
        stream.accept(dict(rgb='cG5n', observation_id=3, actions=[dict(action_id=1, status='failed')]))
        with patch('navgpt.planner.observations.time.monotonic', return_value=11):
            self.assertTrue(stream.should_deliver(stream.latest, codex=True))

    async def test_async_tool_feedback_omits_old_actions_and_camera_parameters(self):
        from navgpt.planner.tools.go2_tools import register
        tools = {}
        class Registry:
            def tool(self, **_):
                def register_tool(fn):
                    tools[fn.__name__] = fn
                    return fn
                return register_tool
        def call(name, _):
            self.assertEqual(name, 'go2__start_action')
            return dict(status='running', action_id=2, observation=dict(rgb='cG5n',
                        intrinsics={'fx': 400}, pose={'x': 0},
                        actions=[dict(action_id=1, status='succeeded')]))
        register(Registry(), call, lambda _: None, lambda *args: None)
        with patch.dict('os.environ', {'NAVGPT_GO2_ASYNC_ACTIONS': '1'}):
            content = await tools['navigate_relative'](turn_deg=0, distance_m=1)
        result = json.loads(content[0])
        self.assertEqual(result['action_id'], 2)
        self.assertNotIn('actions', result['observation'])
        self.assertNotIn('intrinsics', result['observation'])
        self.assertEqual(result['observation']['pose'], {'x': 0})
        self.assertEqual(len(content), 2)

    async def test_codex_context_budget_is_applied_only_to_robot_tasks(self):
        from navgpt.planner.runtimes.codex import runtime_config
        with tempfile.TemporaryDirectory() as directory, patch.dict('os.environ', {'CODEX_HOME': directory}):
            ctx = SimpleNamespace(mcp_env={'NAVGPT_CONDITION': 'go2',
                                  'NAVGPT_GO2_CONTEXT_BUDGET_TOKENS': '24000'}, timeout=10)
            # A local history budget must never set the native SDK threshold.
            self.assertEqual(runtime_config(ctx)['model_auto_compact_token_limit'], 96000)
            ctx.mcp_env['NAVGPT_CODEX_AUTO_COMPACT_TOKENS'] = '128000'
            self.assertEqual(runtime_config(ctx)['model_auto_compact_token_limit'], 128000)
            ctx.mcp_env['NAVGPT_CONDITION'] = 'planner_basic'
            self.assertNotIn('model_auto_compact_token_limit', runtime_config(ctx))

    async def test_completed_result_is_delivered_once_then_stationary_frames_do_not_steer(self):
        stream = MotionObservationStream(SimpleNamespace(mcp_env={'NAVGPT_GO2_OBSERVATION_MIN_INTERVAL_S': '0'}), MagicMock())
        turn = SimpleNamespace(steer=AsyncMock())
        completed = dict(rgb='cG5n', actions=[dict(action_id=1, status='succeeded')])
        delivery = asyncio.create_task(stream.steer(turn))
        try:
            stream.accept(completed)
            await asyncio.sleep(0)
            turn.steer.assert_awaited_once()
            self.assertFalse(stream.pending_results)
            for index in range(5):
                stream.accept(dict(completed, observation_id=index))
                await asyncio.sleep(0)
            turn.steer.assert_awaited_once()
            # A new action must still receive live images and its final result.
            stream.response_finished()
            stream.accept(dict(rgb='cG5n', actions=[dict(action_id=2, status='running')]))
            await asyncio.sleep(0)
            self.assertTrue(stream.active)
            self.assertEqual(turn.steer.await_count, 2)
            stream.accept(dict(rgb='cG5n', actions=[dict(action_id=2, status='succeeded')]))
            await asyncio.sleep(0)
            self.assertEqual(turn.steer.await_count, 3)
            self.assertFalse(stream.pending_results)
        finally:
            delivery.cancel()
            await asyncio.gather(delivery, return_exceptions=True)

    async def test_failed_or_cancelled_steer_preserves_completed_result(self):
        for error in (RuntimeError('turn ended'), asyncio.CancelledError()):
            with self.subTest(error=type(error).__name__):
                stream = MotionObservationStream(SimpleNamespace(mcp_env={}), MagicMock())
                stream.accept(dict(rgb='cG5n', actions=[dict(action_id=1, status='succeeded')]))
                turn = SimpleNamespace(steer=AsyncMock(side_effect=error))
                if isinstance(error, asyncio.CancelledError):
                    with self.assertRaises(asyncio.CancelledError):
                        await stream.steer(turn)
                else:
                    await stream.steer(turn)
                self.assertTrue(stream.pending_results)

    async def test_steer_does_not_acknowledge_results_arriving_during_delivery(self):
        stream = MotionObservationStream(SimpleNamespace(mcp_env={}), MagicMock())
        first = dict(rgb='cG5n', actions=[dict(action_id=1, status='succeeded')])
        second = dict(rgb='cG5n', actions=[dict(action_id=2, status='succeeded')])
        stream.accept(first)
        async def steer(_):
            stream.accept(second)
        turn = SimpleNamespace(steer=AsyncMock(side_effect=steer))
        # End the consumer after the first successful delivery, before sending
        # the result that arrived while that delivery was in flight.
        with patch.object(stream, 'next_frame', AsyncMock(side_effect=[first, asyncio.CancelledError()])):
            with self.assertRaises(asyncio.CancelledError):
                await stream.steer(turn)
        self.assertEqual(stream.delivered_results, {1})
        self.assertTrue(stream.pending_results)

    async def test_claude_acknowledges_results_only_when_a_query_is_sent(self):
        stream = MotionObservationStream(SimpleNamespace(mcp_env={}), MagicMock())
        client = SimpleNamespace(query=AsyncMock())
        queued = ['live_frame']
        completed = dict(rgb='cG5n', actions=[dict(action_id=1, status='succeeded')])
        delivery = asyncio.create_task(stream.query(client, queued))
        try:
            stream.accept(completed)
            await asyncio.sleep(0)
            client.query.assert_not_awaited()
            self.assertTrue(stream.pending_results)
            queued.clear()
            stream.accept(completed)
            await asyncio.sleep(0)
            client.query.assert_awaited_once()
            self.assertFalse(stream.pending_results)
            queued.clear()
            stream.accept(completed)
            await asyncio.sleep(0)
            client.query.assert_awaited_once()
        finally:
            delivery.cancel()
            await asyncio.gather(delivery, return_exceptions=True)
