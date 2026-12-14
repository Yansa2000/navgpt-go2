"""Event images remain available without periodic image pushes."""
import asyncio
import base64
from io import BytesIO
import json
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock

from PIL import Image
from navgpt.planner import motion_status as status
from navgpt.planner.tools.go2_tools import register


def context():
    return SimpleNamespace(mcp_env={'NAVGPT_CONDITION':'go2', 'NAVGPT_GO2_ASYNC_ACTIONS':'1',
                                   'NAVGPT_SERVER_URL':'http://robot', 'NAVGPT_ROBOT_TASK_ID':'task',
                                   'NAVGPT_GO2_STATUS_POLL_INTERVAL_S':'.01'}, timeout=10)


def completed(identity=1):
    return dict(action_id=identity, tool='navigate_relative', status='succeeded',
                result=dict(status='succeeded', stop_confirmed=True))


def png():
    data=BytesIO()
    Image.new('RGB',(2,2)).save(data,format='PNG')
    return base64.b64encode(data.getvalue()).decode()


class MotionStatusTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.ctx=context()
        self.sink=SimpleNamespace(emit=Mock(), last_step_result=None)
        self.stream=status.MotionStatusStream(self.ctx,self.sink)
        camera=patch.object(status, '_observation', return_value={'rgb':png()})
        self.camera=camera.start()
        self.addCleanup(camera.stop)

    async def test_startup_and_new_user_input_attach_event_images(self):
        codex=await status.codex_prompt(self.ctx,'start',self.sink)
        self.assertEqual(len(codex),2)
        self.assertTrue(codex[0].text.startswith('start'))
        claude=await status.claude_prompt(self.ctx,'reply',self.sink)
        message=await anext(claude)
        self.assertEqual(message['message']['content'][1]['type'],'image')
        blocks=await status.prompt_blocks(self.ctx,'new text',self.sink)
        self.assertEqual(blocks[1]['type'],'image_url')
        self.assertEqual(self.camera.call_count,3)

    async def test_poll_endpoint_has_no_camera_request(self):
        with patch.object(status.requests,'post') as post:
            post.return_value.json.return_value={'outputs':{'actions':[]}}
            self.assertEqual(status._capture(self.ctx),{'actions':[]})
        self.assertTrue(post.call_args.args[0].endswith('/call/go2__action_status'))

    async def test_running_status_does_not_queue_periodic_model_input(self):
        self.stream.mark_running([json.dumps(dict(status='running',action_id=1))])
        for _ in range(4):
            self.stream.accept({'actions':[dict(action_id=1,status='running')]})
        self.assertTrue(self.stream.active)
        self.assertTrue(self.stream.queue.empty())
        self.assertFalse(self.stream.pending_results)

    async def test_background_polling_never_fetches_camera_even_on_completion(self):
        with patch.object(status, '_capture', return_value={'actions':[completed()]}) as poll:
            async with self.stream:
                for _ in range(50):
                    if poll.call_count >= 3:
                        break
                    await asyncio.sleep(.002)
                self.assertGreaterEqual(poll.call_count,3)
                self.assertTrue(self.stream.pending_results)
                self.camera.assert_not_called()

    async def test_claude_queued_feedback_leaves_later_result_pending(self):
        self.stream.accept({'actions':[completed()]})
        client=SimpleNamespace(query=Mock())
        await asyncio.wait_for(self.stream.query(client,['action_result']),1)
        client.query.assert_not_called()
        self.camera.assert_not_called()
        self.assertTrue(self.stream.pending_results)

    async def test_completion_seen_in_event_image_is_not_delivered_again_by_poll(self):
        self.ctx.motion_status_stream=self.stream
        self.camera.return_value={'rgb':png(),'actions':[completed()]}
        blocks=await status.prompt_blocks(self.ctx,'start',self.sink)
        self.assertIn('action_id',blocks[0]['text'])
        self.stream.accept({'actions':[completed()]})
        self.assertFalse(self.stream.pending_results)
        self.assertFalse(self.stream.completed_results)

    async def test_completed_action_steers_once_with_event_image(self):
        self.stream.accept({'actions':[completed()], 'rgb':png()})
        calls=[]
        class Turn:
            async def steer(_, inputs): calls.append(inputs)
        task=asyncio.create_task(self.stream.steer(Turn()))
        for _ in range(30):
            if calls: break
            await asyncio.sleep(.001)
        task.cancel()
        await asyncio.gather(task,return_exceptions=True)
        self.assertEqual(len(calls),1)
        self.assertEqual(len(calls[0]),2)
        self.camera.assert_called_once()
        self.assertIn('action_id',calls[0][0].text)
        self.assertNotIn('base64',calls[0][0].text)
        self.assertFalse(self.stream.pending_results)

    async def test_completed_feedback_survives_service_eviction(self):
        self.stream.accept({'actions':[completed()]})
        self.stream.accept({'actions':[]})
        result=await self.stream.next_delivery()
        self.assertEqual(result['actions'][0]['action_id'],1)
        self.stream.mark_delivered(result)
        self.assertFalse(self.stream.pending_results)

    async def test_failed_delivery_preserves_completion_for_retry(self):
        self.stream.accept({'actions':[completed()]})
        class Turn:
            async def steer(_, inputs): raise RuntimeError('disconnected')
        with self.assertRaisesRegex(RuntimeError,'disconnected'):
            await self.stream.steer(Turn())
        self.assertTrue(self.stream.pending_results)
        self.assertEqual((await self.stream.next_delivery())['actions'][0]['action_id'],1)

    async def test_result_arriving_during_delivery_is_not_acknowledged(self):
        self.stream.accept({'actions':[completed()]})
        first=await self.stream.next_delivery()
        self.stream.accept({'actions':[completed(2)]})
        self.stream.mark_delivered(first)
        self.assertTrue(self.stream.pending_results)
        self.assertEqual((await self.stream.next_delivery())['actions'][0]['action_id'],2)

    async def test_pending_results_are_added_to_next_event_prompt(self):
        self.ctx.motion_status_stream=self.stream
        self.stream.accept({'actions':[completed()], 'rgb':png()})
        prompt=await status.prompt_blocks(self.ctx,'continue',self.sink)
        self.assertIn('action_id',prompt[0]['text'])
        self.assertEqual(prompt[1]['type'],'image_url')
        self.assertFalse(self.stream.pending_results)

    async def test_stop_confirmation_before_wait_is_kept(self):
        with patch.object(status.requests,'post') as post:
            post.return_value.json.return_value={'outputs':{'stop_confirmed':True}}
            await status.confirm_wait_stop(self.ctx,self.sink)
            post.return_value.json.return_value={'outputs':{'stop_confirmed':False}}
            with self.assertRaises(RuntimeError):
                await status.confirm_wait_stop(self.ctx,self.sink)


class ExplicitCameraToolsTests(unittest.IsolatedAsyncioTestCase):
    async def invoke(self,name,reply,**arguments):
        methods={}
        class Server:
            def tool(self,**kw):
                def decorate(fn): methods[fn.__name__]=fn; return fn
                return decorate
        call=Mock(side_effect=lambda endpoint, args: {'rgb':png()} if endpoint == 'go2__observe_forward' and name != 'observe_forward' else reply)
        with patch.dict(os.environ,{'NAVGPT_ROBOT_TASK_ID':'task','NAVGPT_GO2_ASYNC_ACTIONS':'1'}):
            register(Server(),call,lambda _:None,lambda *args:None)
            result=await methods[name](**arguments)
        return result,call

    async def test_explicit_forward_observation_returns_image_and_action_status(self):
        result,call=await self.invoke('observe_forward',{'rgb':png(),'actions':[completed()]})
        self.assertEqual(call.call_args.args[0],'go2__observe_forward')
        self.assertTrue(any(not isinstance(item,str) for item in result))
        self.assertIn('action_id',result[0])

    async def test_memory_listing_attaches_current_camera(self):
        result,call=await self.invoke('observe_node',{'places':[]})
        self.assertEqual(call.call_count,2)
        self.assertEqual(len(result),3)
        self.assertEqual(result[1],'当前前向图：')

    async def test_motion_reuses_server_observation_without_second_fetch(self):
        result,call=await self.invoke('navigate_relative',{'status':'running','action_id':1,
            'observation':{'rgb':png()}},turn_deg=0,distance_m=1.)
        self.assertEqual(call.call_count,1)
        self.assertEqual(len(result),2)
        self.assertIn('observation',json.loads(result[0]))
        self.assertNotIn('rgb',json.loads(result[0])['observation'])

    async def test_async_receipt_attaches_one_current_view(self):
        result,call=await self.invoke('navigate_relative',{'status':'running','action_id':1},
                                    turn_deg=0,distance_m=1.)
        self.assertEqual([c.args[0] for c in call.call_args_list],
                         ['go2__start_action','go2__observe_forward'])
        self.assertEqual(json.loads(result[0])['status'],'running')
        self.assertEqual(len(result),2)
