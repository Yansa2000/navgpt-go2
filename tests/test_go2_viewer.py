"""Go2 viewer discovery, live artifacts, HTTP routing and browser script behavior."""
import asyncio
import base64
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.request import build_opener, ProxyHandler, Request

urlopen = build_opener(ProxyHandler({})).open

from navgpt.planner import go2view, viewer
from navgpt.robot import monitor


class Go2ViewerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.directory = self.root / 'go2_forward' / 'task1'
        self.directory.mkdir(parents=True)
        self.meta = dict(platform='go2', task_id='task1', instruction='去门口 <观察>', save_frames=True)
        (self.directory / 'task.json').write_text(json.dumps(self.meta))
        self.events = [dict(kind='tool_use', id='call1', name='mcp__env__navigate_relative',
                            input=dict(turn_deg=0, distance_m=2), t=1),
                       dict(kind='tool_result', tool_use_id='call1', t=3,
                            texts=[json.dumps(dict(content=[dict(type='text',text=json.dumps(
                                dict(status='blocked',places=[dict(id=0,xy=[0,0])])))]))]),
                       dict(kind='tool_use', id='call2', name='mcp__env__observe_forward', input={},t=4)]
        self.write_events()

    def write_events(self):
        (self.directory / 'task.jsonl').write_text('\n'.join(json.dumps(e) for e in self.events)+'\n{"kind":')

    def server(self):
        root = self.root
        class Handler(viewer.Handler):
            pass
        Handler.root = root
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        def close():
            server.shutdown()
            server.server_close()
            thread.join()
        self.addCleanup(close)
        return 'http://127.0.0.1:'+str(server.server_port)

    def test_active_message_http_endpoint_validates_round_and_retries(self):
        self.meta.update(instruction_running=True, conversation_enabled=True)
        (self.directory / 'task.json').write_text(json.dumps(self.meta))
        base = self.server()
        url = base + '/run/go2_forward/task/task1/message'
        payload = dict(text='先停下，等我确认方向', instruction_round=0, message_id='a' * 32)
        def send(body):
            return urlopen(Request(url, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'}))
        for _ in range(2):
            with send(payload) as response:
                self.assertEqual(response.status, 202)
        self.assertEqual(len(list((self.directory / 'messages-0').glob('*.json'))), 1)
        with self.assertRaises(HTTPError) as error:
            send(dict(payload, instruction_round=1))
        self.assertEqual(error.exception.code, 409)
        with urlopen(base + '/run/go2_forward/task/task1') as response:
            self.assertEqual(response.headers['Cache-Control'], 'no-store')
            self.assertNotIn('Planner 每轮输入与输出', response.read().decode())

    def test_discovery_and_tool_progress_work_without_summary_or_complete_json_line(self):
        runs=viewer.list_runs(self.root)
        self.assertEqual(runs[0]['platform'], 'go2')
        index=viewer.render_index(runs).decode()
        self.assertIn('run/go2_forward/task/task1',index)
        self.assertIn('&lt;观察&gt;',index)
        run=viewer.load_run(self.root,'go2_forward')
        self.assertIn('Go2',viewer.render_run(self.root,run).decode())
        data=go2view.load_data(self.directory)
        self.assertEqual([c['status'] for c in data['calls']],['blocked','执行中'])
        self.assertEqual([c['sequence'] for c in data['calls']],[1,2])
        self.assertEqual(data['calls'][0]['duration'],2)
        self.assertEqual(data['state']['places'][0]['id'],0)

    def test_live_snapshot_and_offline_result_are_preserved(self):
        (self.directory/'monitor.json').write_text(json.dumps(dict(
            trajectory=[[0,0],[1,0]],pose=dict(x=1,y=0,yaw=0),observed_at=100,
            places=[dict(id=0,xy=[0,0]),dict(id=1,xy=[1,0])],ended=True)))
        (self.directory/'camera.jpg').write_bytes(b'camera')
        (self.directory/'result.json').write_text(json.dumps(dict(platform='go2',stop=dict(stop_confirmed=True))))
        (self.directory/'monitor_error.json').write_text(json.dumps(dict(error='disconnected')))
        data=go2view.load_data(self.directory)
        self.assertTrue(data['finished'])
        self.assertEqual(data['state']['trajectory'],[[0,0],[1,0]])
        self.assertEqual(data['camera_file'],'camera.jpg')
        self.assertEqual(data['monitor_error'],'disconnected')
        self.assertTrue(viewer.list_runs(self.root)[0]['tasks'][0]['finished'])

    def test_planner_evidence_round_trip_and_path_restrictions(self):
        from navgpt.planner.runner import EventSink
        from navgpt.planner.request_trace import artifact_path
        image = 'data:image/jpeg;base64,' + base64.b64encode(b'actual model image').decode()
        payload = dict(model='test', messages=[dict(role='user', content=[dict(type='image_url', image_url=dict(url=image))])])
        sink = EventSink(self.directory / 'task.jsonl')
        identity = sink.record_planner_input(payload)
        sink.emit('planner_request', dict(request_id=identity, duration_s=1, status_code=200))
        sink.emit('planner_response', dict(request_id=identity, message=dict(content='观察'), finish_reason='tool_calls'))
        sink.emit('tool_use', dict(id='observed', name='observe_forward', input={}, request_id=identity))
        sink.close()
        saved = json.loads(artifact_path(self.directory, identity + '.json').read_text())
        ref = saved['input']['messages'][0]['content'][0]['image_url']['url']
        self.assertEqual(artifact_path(self.directory, ref.split(':', 1)[1]).read_bytes(), b'actual model image')
        self.assertEqual(payload['messages'][0]['content'][0]['image_url']['url'], image)
        with self.assertRaises(ValueError):
            artifact_path(self.directory, '../task.json')
        target = artifact_path(self.directory, 'a' * 32 + '.json')
        target.symlink_to(self.directory / 'task.json')
        with self.assertRaises(ValueError):
            artifact_path(self.directory, target.name)
        other = self.root / 'other'
        other.mkdir()
        (other / 'planner_inputs').symlink_to(self.directory / 'planner_inputs', target_is_directory=True)
        with self.assertRaises(ValueError):
            artifact_path(other, identity + '.json')

    def test_disabled_image_recording_retains_only_digest(self):
        from navgpt.planner.request_trace import save_input
        image = 'data:image/png;base64,' + base64.b64encode(b'image bytes').decode()
        identity = save_input(self.directory, dict(image=image), save_images=False)
        folder = self.directory / 'planner_inputs'
        saved = json.loads((folder / (identity + '.json')).read_text())
        self.assertFalse(saved['images_saved'])
        self.assertTrue(saved['input']['image'].startswith('artifact-unavailable:'))
        self.assertEqual(len(list(folder.iterdir())), 1)

    def test_http_task_data_and_camera_and_simulation_coexist(self):
        (self.directory/'camera.jpg').write_bytes(b'jpeg-data')
        sim=self.root/'simulation';sim.mkdir()
        (sim/'summary.json').write_text(json.dumps(dict(config={},episodes=[],aggregate={})))
        base=self.server()
        with urlopen(base+'/') as r:
            text=r.read().decode();self.assertIn('simulation',text);self.assertIn('go2_forward',text)
        with urlopen(base+'/run/go2_forward/task/task1') as r:
            text=r.read().decode()
            for title in ('工具调用','Planner 最新回复','Planner 对话','用户指令','已访问节点地点图','实时前向画面'):
                self.assertIn(title,text)
            self.assertNotIn('只读观测，不发送运动、停车或心跳指令。',text)
            self.assertIn("<base href='../../../'>",text)
            self.assertNotIn('id="goutcomes"', text)
            self.assertNotIn('id="grequests"', text)
            self.assertNotIn('Planner 每轮输入与输出', text)
            self.assertIn('完成总时间', text)
            self.assertIn('最终成功需要 Planner 判定成功且用户核实成功', text)
        with urlopen(base+'/run/go2_forward/task/task1/data') as r:
            self.assertEqual(r.headers['Cache-Control'],'no-store')
            self.assertEqual(len(json.load(r)['calls']),2)
        with urlopen(base+'/run/go2_forward/task/task1/camera') as r:
            self.assertEqual(r.headers['Content-Type'],'image/jpeg')
            self.assertEqual(r.read(),b'jpeg-data')
        with urlopen(base+'/run/simulation') as r:
            self.assertEqual(r.status,200)
        with self.assertRaises(HTTPError):
            urlopen(base+'/run/go2_forward/ep/0')

    def test_pending_instruction_is_validated_and_accepted_only_once(self):
        (self.directory/'task.json').write_text(json.dumps(dict(self.meta, awaiting_instruction=True)))
        endpoint = self.server()+'/run/go2_forward/task/task1'
        def submit(instruction):
            return urlopen(Request(endpoint+'/instruction', json.dumps(
                dict(instruction=instruction)).encode(), {'Content-Type':'application/json'}))
        with urlopen(endpoint+'/data') as r:
            self.assertTrue(json.load(r)['accepting_instruction'])
        with self.assertRaises(HTTPError) as exc:
            submit('  ')
        self.assertEqual(exc.exception.code, 400)
        with submit('  到门口后停下  ') as r:
            self.assertEqual(r.status, 202)
        with self.assertRaises(HTTPError) as exc:
            submit('返回')
        self.assertEqual(exc.exception.code, 409)
        with urlopen(endpoint+'/data') as r:
            data = json.load(r)
            self.assertFalse(data['accepting_instruction'])
            self.assertEqual(data['meta']['instruction'], '到门口后停下')
        (self.directory/'task.json').write_text(json.dumps(dict(
            self.meta, awaiting_instruction=True, instruction_round=1)))
        request = Request(endpoint+'/instruction', json.dumps(
            dict(finish=True, instruction_round=1)).encode(), {'Content-Type':'application/json'})
        with urlopen(request) as r:
            self.assertEqual(r.status, 202)
        self.assertEqual(json.loads((self.directory/'instruction-1.json').read_text()), {'finish': True})
        with self.assertRaises(HTTPError) as exc:
            urlopen(request)
        self.assertEqual(exc.exception.code, 409)

    def test_interrupt_endpoint_targets_only_the_running_round(self):
        meta_path = self.directory / 'task.json'
        meta_path.write_text(json.dumps(dict(self.meta, instruction_running=True, instruction_round=2)))
        endpoint = self.server() + '/run/go2_forward/task/task1'

        def interrupt(round_number):
            return urlopen(Request(endpoint + '/interrupt', json.dumps(
                dict(instruction_round=round_number)).encode(), {'Content-Type': 'application/json'}))

        with self.assertRaises(HTTPError) as stale:
            interrupt(1)
        self.assertEqual(stale.exception.code, 409)
        for _ in range(2):
            with interrupt(2) as response:
                self.assertEqual(response.status, 202)
        self.assertFalse((self.directory / 'interrupt-1.json').exists())
        with urlopen(endpoint + '/data') as response:
            state = json.load(response)
            self.assertTrue(state['interruptible'])
            self.assertTrue(state['interrupt_pending'])
        meta_path.write_text(json.dumps(dict(self.meta, instruction_running=False, instruction_round=2)))
        with self.assertRaises(HTTPError) as idle:
            interrupt(2)
        self.assertEqual(idle.exception.code, 409)

    def test_user_verification_generates_report_after_http_acceptance(self):
        from navgpt.robot import evaluation
        record = evaluation.InstructionEvaluation(0, '到门口停下', 'openai_compatible',
                                                  time.time(), time.perf_counter(), {}).finish()
        record.update(planner_ended=True, planner_success=True, completion_time_s=3.)
        (self.directory / 'evaluation-0.json').write_text(json.dumps(record))
        endpoint = self.server() + '/run/go2_forward/task/task1'
        entered, release = threading.Event(), threading.Event()
        renderer = evaluation.render_report
        def blocked_report(record):
            entered.set()
            release.wait(3)
            return renderer(record)
        request = Request(endpoint + '/verification', json.dumps(dict(
            instruction_round=0, success=True)).encode(), {'Content-Type': 'application/json'})
        with patch.object(evaluation, 'render_report', side_effect=blocked_report):
            try:
                with urlopen(request) as response:
                    self.assertEqual(response.status, 202)
                self.assertTrue(entered.wait(1))
                with urlopen(endpoint + '/data') as response:
                    self.assertEqual(json.load(response)['evaluations'][0]['report_status'], 'pending')
                with self.assertRaises(HTTPError) as pending:
                    urlopen(endpoint + '/report/0.html')
                self.assertEqual(pending.exception.code, 404)
            finally:
                release.set()
            deadline = time.monotonic() + 3
            while not (self.directory / 'report-0.json').exists():
                self.assertLess(time.monotonic(), deadline)
                time.sleep(.01)
        with urlopen(endpoint + '/report/0.json') as response:
            self.assertTrue(json.load(response)['success'])
        with urlopen(endpoint + '/report/0.html') as response:
            self.assertIn('text/html', response.headers['Content-Type'])
            self.assertIn('任务结果：成功', response.read().decode())
        with urlopen(request) as response:
            self.assertEqual(response.status, 202)  # Same verdict is idempotent.
        request.data = json.dumps(dict(instruction_round=0, success=False)).encode()
        with self.assertRaises(HTTPError) as conflict:
            urlopen(request)
        self.assertEqual(conflict.exception.code, 409)
        request.data = json.dumps(dict(instruction_round=0, success='true')).encode()
        with self.assertRaises(HTTPError) as invalid:
            urlopen(request)
        self.assertEqual(invalid.exception.code, 400)

    def test_keyframes_include_archived_evidence_and_linked_legacy_images(self):
        self.events.extend([
            dict(kind='assistant_text', text='我先观察。', t=4.1),
            dict(kind='assistant_text', text='看到了入口。', t=4.2),
            dict(kind='tool_result', tool_use_id='call2', t=5, texts=[json.dumps(
                dict(observation_id=2, node_id=0, places=[dict(id=0,xy=[0,0],has_image=True)]))]),
        ])
        self.write_events()
        archived, legacy = 'keyframe_4.png', 'obs_0001_step000.jpg'
        (self.directory/archived).write_bytes(b'archived evidence')
        (self.directory/legacy).write_bytes(b'older evidence')
        (self.directory/'frames.jsonl').write_text(json.dumps(
            dict(tool='observe_forward', call=1, kind='view', file=legacy)))
        (self.directory/'monitor.json').write_text(json.dumps(dict(places=[
            dict(id=0,xy=[0,0],has_image=True),
            dict(id=1,xy=[1,0],has_image=True,observation_id=4),
            dict(id=2,xy=[2,0],has_image=True,observation_id=8),
        ])))
        endpoint = self.server()+'/run/go2_forward/task/task1'
        with urlopen(endpoint+'/data') as r:
            data = json.load(r)
        self.assertEqual([p.get('keyframe') for p in data['state']['places']], [legacy, archived, None])
        self.assertEqual([m['text'] for m in data['notes']], ['我先观察。','看到了入口。'])
        with urlopen(endpoint+'/keyframe/'+archived) as r:
            self.assertEqual(r.headers['Content-Type'], 'image/png')
            self.assertEqual(r.read(), b'archived evidence')
        with self.assertRaises(HTTPError) as exc:
            urlopen(endpoint+'/keyframe/task.json')
        self.assertEqual(exc.exception.code, 404)

    def test_paths_cannot_escape_outputs_and_missing_task_is_not_created(self):
        with self.assertRaises(ValueError):
            go2view.task_dir(self.root,'..','task1')
        with self.assertRaises(ValueError):
            go2view.task_dir(self.root,'go2_forward','unknown')
        outside=self.root.parent
        (self.root/'escaped').symlink_to(outside,target_is_directory=True)
        with self.assertRaises(ValueError):
            go2view.task_dir(self.root,'escaped',self.root.name)
        self.assertFalse((self.root/'go2_forward'/'unknown').exists())

    def test_recorder_uses_only_read_endpoint_and_handles_disconnect_and_task_mismatch(self):
        cfg=SimpleNamespace(env_url='http://robot:9300',live=True)
        reply=Mock()
        reply.json.return_value=dict(task_id='task1',rgb=base64.b64encode(b'jpeg').decode(),
                                     places=[dict(id=0,xy=[0,0])])
        with patch.object(monitor.requests,'get',return_value=reply) as get:
            asyncio.run(monitor.record_once(cfg,self.directory,'task1'))
            self.assertEqual(get.call_args.args[0],'http://robot:9300/monitor')
            self.assertEqual(get.call_args.kwargs['params']['task_id'],'task1')
        self.assertEqual((self.directory/'camera.jpg').read_bytes(),b'jpeg')
        self.assertNotIn('rgb',go2view.read_json(self.directory/'monitor.json'))
        with patch.object(monitor.requests,'get',side_effect=OSError('offline')):
            asyncio.run(monitor.record_once(cfg,self.directory,'task1'))
        self.assertEqual(go2view.load_data(self.directory)['monitor_error'],'offline')
        reply.json.return_value=dict(task_id='other',rgb=base64.b64encode(b'wrong').decode())
        with patch.object(monitor.requests,'get',return_value=reply):
            asyncio.run(monitor.record_once(cfg,self.directory,'task1'))
        self.assertEqual((self.directory/'camera.jpg').read_bytes(),b'jpeg')

    def test_recorder_archives_each_current_keyframe_once(self):
        cfg = SimpleNamespace(env_url='http://robot:9300', live=True)
        state, frame = Mock(), Mock()
        state.json.side_effect = lambda: dict(task_id='task1', places=[dict(id=0, kind='start', observation_id=3)])
        frame.content = b'\x89PNG\r\n\x1a\nexample'
        with patch.object(monitor.requests, 'get', side_effect=[state, frame, state]) as get:
            asyncio.run(monitor.record_once(cfg, self.directory, 'task1'))
            asyncio.run(monitor.record_once(cfg, self.directory, 'task1'))
        self.assertEqual(get.call_args_list[1].args, ('http://robot:9300/monitor/keyframe',))
        self.assertEqual(get.call_args_list[1].kwargs['params'], dict(task_id='task1', observation_id=3))
        self.assertEqual((self.directory/'keyframe_3.png').read_bytes(), frame.content)

    def test_recorder_retries_unnamed_turn_frame_and_archives_once(self):
        cfg = SimpleNamespace(env_url='http://robot:9300', live=False)
        places = [dict(id=1, kind='turn', name=None, observation_id=261)]
        frame = Mock(content=b'\x89PNG\r\n\x1a\nturn')
        with patch.object(monitor.requests, 'get', side_effect=[OSError('offline'), frame]) as get:
            for _ in range(3):
                monitor.archive_keyframes(cfg, self.directory, 'task1', places)
        self.assertEqual(get.call_count, 2)
        self.assertEqual((self.directory/'keyframe_261.png').read_bytes(), frame.content)

    def test_session_history_retains_maps_and_keyframes_after_next_instruction(self):
        cfg = SimpleNamespace(robot_instruction='第一轮巡逻')
        old = dict(task_id='old', places=[dict(id=0, xy=[0, 0], observation_id=7)],
                   trajectory=[[0, 0], [2, 1]], pose=dict(x=2, y=1, yaw=0), recorded_at=1)
        (self.directory/'keyframe_7.png').write_bytes(b'old frame')
        monitor.archive_map(cfg, self.directory, old)
        self.meta['instruction_round'] = 1
        (self.directory/'task.json').write_text(json.dumps(self.meta))
        # Polling the old task while awaiting a new instruction keeps its round.
        monitor.archive_map(cfg, self.directory, old)
        current = dict(task_id='new', places=[dict(id=0, xy=[0, 0], observation_id=8)],
                       trajectory=[[0, 0]], recorded_at=2)
        cfg.robot_instruction = '第二轮巡逻'
        monitor.archive_map(cfg, self.directory, current)
        (self.directory/'monitor.json').write_text(json.dumps(current))
        data = go2view.load_data(self.directory)
        self.assertEqual(data['state']['task_id'], 'new')
        self.assertEqual(len(data['history']), 1)
        history = data['history'][0]
        self.assertEqual(history['instruction_round'], 0)
        self.assertEqual(history['instruction'], '第一轮巡逻')
        self.assertEqual(history['state']['trajectory'], old['trajectory'])
        self.assertEqual(history['state']['places'][0]['keyframe'], 'keyframe_7.png')
        self.assertEqual(go2view.load_data(self.directory)['history'], data['history'])

    @unittest.skipUnless(shutil.which('node'),'requires Node for browser script checks')
    def test_browser_script_renders_tools_map_frame_and_pause(self):
        harness=r'''
const vm=require('vm'), assert=require('assert').strict;
class Element {
 constructor(){this.children=[];this.attrs={};this.textContent='';this.hidden=false;this.scrollTop=0}
 setAttribute(k,v){this.attrs[k]=v} removeAttribute(k){delete this.attrs[k]} append(...nodes){this.children.push(...nodes)}
 replaceChildren(){this.children=[]}
}
const elements={}, document={getElementById:id=>elements[id]||(elements[id]=new Element()),createElement:()=>new Element(),createElementNS:()=>new Element()};
const state={meta:{instruction:'前往门口'},calls:[{sequence:1,id:'a',name:'navigate_relative',input:{distance_m:2},t:1,status:'执行中',result:[]}],notes:[{kind:'assistant_text',text:'前进',t:2},{kind:'assistant_text',text:'停下',t:3}],state:{places:[{id:0,xy:[0,0],kind:'start',keyframe:'keyframe_4.png'}],pose:{x:1,y:0,yaw:0},trajectory:[[0,0],[1,0]],recorded_at:100,frame_age_s:.1,max_age_s:.3,navigation_valid:true},result:{},camera_version:'1',server_time:100};
let schedule, posted, postedUrl;
const context={crypto:{getRandomValues:values=>values.fill(170)},document,window:{go2Endpoint:'run/go2/task/task1'},fetch:async(url,options)=>{
 if(url.endsWith('/message')||url.endsWith('/instruction')||url.endsWith('/interrupt')||url.endsWith('/verification')){postedUrl=url;posted=JSON.parse(options.body);return {ok:true,json:async()=>({accepted:true})}}
 return {ok:true,json:async()=>state};
},setTimeout:fn=>{schedule=fn},console};
vm.runInNewContext(SOURCE,context);
setImmediate(async()=>{
 assert.equal(elements.ginstruction.value,'');assert.match(elements['gactive-instruction'].textContent,/前往门口/);assert.equal(elements.gcalls.children.length,1);
 assert.equal(elements.gcalls.children[0].children[0].textContent,'#1 navigate_relative');
 assert.equal(elements.gnotes.children.length,3);
 assert.equal(elements.glatest.textContent,'停下');
 state.interruptible=true;state.meta.conversation_enabled=true;
 await schedule();
 assert.equal(elements.ginstruction.readOnly,false);
 elements.ginstruction.value='先别动，等我确认';
 await schedule();assert.equal(elements.ginstruction.value,'先别动，等我确认');
 await elements['ginstruction-form'].onsubmit({preventDefault(){}});
 assert.ok(postedUrl.endsWith('/message'));assert.equal(posted.text,'先别动，等我确认');
 assert.equal(elements.ginstruction.value,'');
 state.meta.awaiting_user=true;await schedule();
 assert.equal(elements.gstatus.textContent,'等待用户回复');
 elements.ginstruction.value='可以继续';
 await elements['ginstruction-form'].onsubmit({preventDefault(){}});
 assert.equal(posted.text,'可以继续');
 state.interruptible=false;state.meta.conversation_enabled=false;state.meta.awaiting_user=false;
 assert.equal(elements.gbattery.textContent,'电量：未知');
 state.state.battery_percent=18;state.state.battery_age_s=.2;
 await schedule();
 assert.equal(elements.gbattery.textContent,'电量：18%');
 assert.equal(elements.gbattery.attrs['data-low'],'true');
 state.state.battery_age_s=6;
 await schedule();
 assert.equal(elements.gbattery.textContent,'电量：18% · 数据已过期');
 state.state.battery_percent=0;state.state.battery_age_s=0;
 await schedule();
 assert.equal(elements.gbattery.textContent,'电量：0%');
 assert.ok(!('goutcomes' in elements));
 assert.ok(!('grequests' in elements));
 assert.ok(elements.gmap.children.length>3);assert.equal(elements.gcamera.src,'run/go2/task/task1/camera?v=1');
 assert.ok(elements.gdetail.textContent.includes('navigate_relative'));
 elements.gpause.onclick();assert.equal(elements.gpause.textContent,'恢复刷新');
 elements.gnodes.children[0].onclick();assert.ok(elements.gnode.textContent.includes('地点 0'));
 assert.equal(elements.gkeyframe.src,'run/go2/task/task1/keyframe/keyframe_4.png');
 state.history=[{task_id:'old',instruction_round:0,instruction:'历史巡逻',state:{places:[{id:0,xy:[4,4],kind:'turn',keyframe:'keyframe_7.png'}],trajectory:[[0,0],[4,4]]}}];
 await schedule();
 elements['gmap-history'].onchange({currentTarget:{value:'old'}});
 elements.gnodes.children[0].onclick();
 assert.equal(elements.gkeyframe.src,'run/go2/task/task1/keyframe/keyframe_7.png');
 assert.match(elements['gmap-instruction'].textContent,/历史巡逻/);
 await schedule();
 assert.equal(elements['gmap-history'].value,'old');
 assert.equal(elements.gkeyframe.src,'run/go2/task/task1/keyframe/keyframe_7.png');
 elements['gmap-history'].onchange({currentTarget:{value:''}});
 elements.gnodes.children[0].onclick();
 assert.equal(elements.gkeyframe.src,'run/go2/task/task1/keyframe/keyframe_4.png');
 assert.ok(schedule);assert.equal(elements.gerror.textContent,'');
 elements.gpause.onclick();
 state.evaluations=[{instruction_round:0,instruction:'到门口停下',planner_ended:true,planner_success:true,completion_time_s:3,report_status:'unverified'}];
 await schedule();
 let card=elements.gevaluations.children[0];
 assert.match(card.children[0].textContent,/任务核实与报告/);
 assert.equal(card.children[4].textContent,'成功');
 assert.equal(card.children[5].textContent,'失败');
 await card.children[4].onclick();
 assert.deepEqual(posted,{instruction_round:0,success:true});
 assert.match(card.children[3].textContent,/异步生成/);
 state.evaluations[0]={...state.evaluations[0],verification:{success:true},success:true,report_status:'ready'};
 await schedule();
 card=elements.gevaluations.children[0];
 assert.match(card.children[3].textContent,/最终结果：成功/);
 assert.equal(card.children[4].href,'run/go2/task/task1/report/0.html');
 assert.equal(card.children[5].href,'run/go2/task/task1/report/0.json');
 elements.gpause.onclick();
 state.interruptible=true;
 elements.gpause.onclick();
 await schedule();
 assert.equal(elements.ginterrupt.hidden,false);
 await elements.ginterrupt.onclick();
 assert.deepEqual(posted,{instruction_round:0});
 assert.equal(elements.ginterrupt.disabled,true);
 await schedule();
 assert.equal(elements.gstatus.textContent,'正在终止指令');
 state.interruptible=false;
 await schedule();
 assert.equal(elements.ginterrupt.hidden,true);
 state.accepting_instruction=true;
 state.notes.push({kind:'assistant_text',text:'已到门口',t:4},{kind:'driver_error',text:'连接中断',t:5});
 await schedule();
 assert.equal(elements.glatest.textContent,'已到门口');
 assert.equal(elements.ginstruction.readOnly,false);
 elements.ginstruction.value='去门口后停下';
 await schedule();
 assert.equal(elements.ginstruction.value,'去门口后停下');
 await elements['ginstruction-form'].onsubmit({preventDefault(){}});
 assert.equal(posted.instruction,'去门口后停下');
 assert.equal(elements.gsend.hidden,true);
 assert.equal(elements.gnotes.children[0].children[1].textContent,'去门口后停下');
 state.meta={instruction:'去门口后停下',initial_instruction:'去门口后停下',instruction_round:1,
             awaiting_instruction:true,takeover_reason:'manual takeover'};
 state.state.locked=true;
 await schedule();
 assert.match(elements.gstatus.textContent,/人工接管/);
 assert.equal(elements.ginstruction.value,'');
 assert.equal(elements.gsend.hidden,false);
 assert.equal(elements.gcamera.src,'run/go2/task/task1/camera?v=1');
 elements.ginstruction.value='从当前位置继续';
 await elements['ginstruction-form'].onsubmit({preventDefault(){}});
 assert.equal(posted.instruction,'从当前位置继续');
 assert.equal(posted.instruction_round,1);
 state.meta.instruction_round=2;
 state.meta.takeover_reason=null;
 state.state.locked=false;
 state.state.ended=true;
 await schedule();
 assert.equal(elements.gstatus.textContent,'等待输入指令');
 assert.equal(elements.gfinish.hidden,false);
 await elements.gfinish.onclick();
 assert.equal(posted.finish,true);
 assert.equal(posted.instruction_round,2);
});
'''.replace('SOURCE',json.dumps(go2view.JS))
        result=subprocess.run(['node','-e',harness],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
