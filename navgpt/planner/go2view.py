"""Go2 task artifacts and observation page."""
from collections import Counter, defaultdict
import html
import json
import os
import re
import tempfile
import time
from pathlib import Path
from urllib.parse import quote

MAX_INSTRUCTION_LENGTH = 4000
IMAGE_NAME = re.compile(r'(?:keyframe_\d+\.png|obs_\d+_step\d+\.(?:png|jpe?g|webp))')


def read_json(path):
    try:
        value = json.loads(path.read_text())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def task_dir(root, run, task):
    if not all(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', x) for x in (run, task)):
        raise ValueError('invalid task path')
    directory = (root / run / task).resolve()
    directory.relative_to(root.resolve())
    if not (directory / 'task.jsonl').is_file() and not (directory / 'task.json').is_file():
        raise ValueError('no such Go2 task')
    return directory


def list_tasks(directory):
    tasks = []
    for child in directory.iterdir() if directory.is_dir() else []:
        if not child.is_dir() or child.is_symlink():
            continue
        if not (child / 'task.jsonl').is_file() and not (child / 'task.json').is_file():
            continue
        meta = read_json(child / 'task.json')
        result = read_json(child / 'result.json')
        tasks.append(dict(id=child.name, instruction=meta.get('instruction', result.get('instruction', '')),
                          finished=bool(result), error=result.get('error'),
                          awaiting_instruction=awaiting_instruction(child, meta, result),
                          mtime=child.stat().st_mtime, model=meta.get('model', '')))
    return sorted(tasks, key=lambda t: t['mtime'], reverse=True)


def task_table(run, tasks):
    rows = []
    for task in tasks:
        url = 'run/{}/task/{}'.format(quote(run, safe=''), quote(task['id'], safe=''))
        if task['awaiting_instruction']:
            status = '等待输入指令'
        else:
            status = '异常结束' if task['error'] else '已结束' if task['finished'] else '进行中 / 待观测'
        rows.append('<tr><td><a href="{}">{}</a></td><td>{}</td><td>{}</td></tr>'.format(
            url, html.escape(task['id']), html.escape(task['instruction']), status))
    return ('<h2>Go2 · {}</h2><table><thead><tr><th>任务</th><th>指令</th><th>状态</th>'
            '</tr></thead><tbody>{}</tbody></table>').format(html.escape(run), ''.join(rows))


def payloads(value, depth=0):
    if depth > 7:
        return
    if isinstance(value, str):
        try:
            yield from payloads(json.loads(value), depth+1)
        except ValueError:
            pass
    elif isinstance(value, dict):
        yield value
        for key in ('content', 'texts', 'text', 'observation'):
            if key in value:
                yield from payloads(value[key], depth+1)
    elif isinstance(value, list):
        for item in value:
            yield from payloads(item, depth+1)


def instruction_path(directory, meta):
    round_number = meta.get('instruction_round', 0)
    return directory / (f'instruction-{round_number}.json' if round_number else 'instruction.json')


def awaiting_instruction(directory, meta, result):
    return meta.get('awaiting_instruction') is True and not result and not instruction_path(directory, meta).exists()


def interrupt_path(directory, round_number):
    return directory / f'interrupt-{round_number}.json'


def request_interrupt(directory, round_number):
    if type(round_number) is not int or round_number < 0:
        raise ValueError('指令轮次无效')
    meta = read_json(directory / 'task.json')
    if (meta.get('instruction_running') is not True or round_number != meta.get('instruction_round', 0)
            or read_json(directory / 'result.json')):
        raise FileExistsError('这条指令已结束或当前没有正在执行的指令')
    path = interrupt_path(directory, round_number)
    try:
        write_submission(path, {})
    except FileExistsError:
        pass  # A second click or a retried request targets the same round.


def submit_instruction(directory, instruction, round_number=0, *, finish=False):
    if type(round_number) is not int or type(finish) is not bool:
        raise ValueError('任务请求无效')
    if finish:
        if round_number <= 0 or instruction is not None:
            raise ValueError('当前请求无法结束会话')
        payload = dict(finish=True)
    else:
        if not isinstance(instruction, str) or not 0 < len(instruction.strip()) <= MAX_INSTRUCTION_LENGTH:
            raise ValueError('请输入 1–4000 字的任务指令')
        payload = dict(instruction=instruction.strip(), submitted_at=time.time(),
                       submitted_monotonic=time.perf_counter())
    meta = read_json(directory / 'task.json')
    if (round_number != meta.get('instruction_round', 0)
            or not awaiting_instruction(directory, meta, read_json(directory / 'result.json'))):
        raise FileExistsError('任务当前不接受指令')
    try:
        write_submission(instruction_path(directory, meta), payload)
    except FileExistsError:
        raise FileExistsError('任务当前不接受指令') from None


def write_submission(path, payload):
    # Linking a complete file allows only one of two simultaneous submissions to win.
    with tempfile.NamedTemporaryFile(dir=path.parent) as temporary:
        temporary.write(json.dumps(payload).encode())
        temporary.flush()
        os.link(temporary.name, path)


def read_rows(path):
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:  # A concurrent writer may not have finished the last line.
            continue
        if isinstance(row, dict):
            yield row


def image_path(directory, name):
    if isinstance(name, str) and IMAGE_NAME.fullmatch(name):
        path = directory / name
        if path.is_file() and not path.is_symlink():
            return path


def legacy_keyframes(directory, calls):
    """Match older delivered RGB frames to the observation metadata in tool results."""
    frames = defaultdict(list)
    for row in read_rows(directory / 'frames.jsonl'):
        if row.get('kind') == 'view' and type(row.get('call')) is int and isinstance(row.get('tool'), str):
            frames[row['tool'], row['call']].append(row.get('file'))
    counts = Counter()
    keyframes = {}
    for call in calls:
        name = call['name']
        counts[name] += 1
        result = call['result']
        if not isinstance(result, dict):
            continue
        batch = result.get('frames')
        observations = [result, result.get('observation'), *(batch if isinstance(batch, list) else [])]
        observations = [obs for obs in observations
                        if isinstance(obs, dict) and type(obs.get('observation_id')) is int]
        files = frames.get((name, counts[name]), ())
        if len(files) != len(observations):
            continue
        for observation, filename in zip(observations, files):
            node_id = observation.get('node_id')
            if type(node_id) is int and image_path(directory, filename):
                keyframes[node_id] = filename
    return keyframes


def attach_keyframes(directory, state, calls):
    places = state.get('places') or []
    legacy = legacy_keyframes(directory, calls) if any(
        'observation_id' not in place and place.get('has_image') is not False for place in places) else {}
    for place in places:
        observation_id = place.get('observation_id')
        filename = (f'keyframe_{observation_id}.png' if type(observation_id) is int else
                    legacy.get(place.get('id')) if place.get('has_image') is not False else None)
        if image_path(directory, filename):
            place['keyframe'] = filename


def load_data(directory):
    calls, by_id, notes, state = [], {}, [], {}
    for row in read_rows(directory / 'task.jsonl'):
        kind = row.get('kind')
        if kind == 'tool_use':
            call = dict(sequence=len(calls)+1, id=row.get('id'), name=str(row.get('name', '')).rsplit('__', 1)[-1],
                        input=row.get('input', {}), t=row.get('t', 0), status='执行中', result=[])
            calls.append(call)
            by_id[call['id']] = call
        elif kind == 'tool_result':
            call = by_id.get(row.get('tool_use_id'))
            decoded = list(payloads(row.get('texts', [])))
            if call is not None:
                structured = next((d for d in decoded if 'content' not in d and 'texts' not in d
                                   and d.get('type') not in ('text', 'image')), None)
                call.update(result=structured if structured is not None else row.get('texts', []),
                            duration=round(row.get('t', 0)-call['t'], 2),
                            status='错误' if row.get('is_error') or any(d.get('isError') for d in decoded) else '已返回')
                for data in decoded:
                    if data.get('status') in ('failed', 'blocked', 'cancelled', 'busy'):
                        call['status'] = data['status']
            # Legacy Go2 tasks can still show visited places from tool results.
            for data in decoded:
                for key in ('places', 'you_are_at_xy', 'navigation_valid', 'place_error'):
                    if key in data:
                        state[key] = data[key]
                if data.get('pose_context'):
                    state['pose'] = data['pose_context']
        elif kind in ('assistant_text', 'driver_error', 'manual_takeover', 'user_instruction', 'user_message', 'instruction_interrupted'):
            message = row.get('text') or row.get('error')
            if message:
                notes.append(dict(kind=kind, text=str(message), t=row.get('t', 0),
                                  **({'message_id': row['message_id']} if row.get('message_id') else {})))
            if kind in ('manual_takeover', 'instruction_interrupted'):
                for call in calls:
                    if call['status'] == '执行中':
                        call['status'] = '已中断'
    state.update(read_json(directory / 'monitor.json'))
    attach_keyframes(directory, state, calls)
    history = []
    for path in (directory / 'maps').glob('*.json'):
        snapshot = read_json(path)
        if (not snapshot.get('task_id') or not isinstance(snapshot.get('state'), dict)
                or snapshot['task_id'] == state.get('task_id')):
            continue
        attach_keyframes(directory, snapshot['state'], [])
        history.append(snapshot)
    history.sort(key=lambda item: (item.get('instruction_round', 0), item['state'].get('recorded_at', 0)))
    result = read_json(directory / 'result.json')
    if result or state.get('takeover_reason'):
        for call in calls:
            if call['status'] == '执行中':
                call['status'] = '未返回（任务结束）' if result else '已中断'
    meta = read_json(directory / 'task.json')
    if not meta:
        meta = dict(instruction=result.get('instruction', ''), task_id=directory.name)
    delivered = {note.get('message_id') for note in notes if note.get('message_id')}
    queued = [read_json(path) for path in directory.glob('messages-*/*.json')]
    for message in sorted((m for m in queued if m.get('id') and m.get('text')),
                          key=lambda m: (m.get('submitted_at', 0), m['id'])):
        if message['id'] not in delivered:
            notes.append(dict(kind='user_message_pending', text=message['text'], message_id=message['id'],
                              t=max(0, message.get('submitted_at', 0)-meta.get('started_at', 0))))
    accepting = awaiting_instruction(directory, meta, result)
    interruptible = meta.get('instruction_running') is True and not result
    interrupt_pending = interruptible and interrupt_path(directory, meta.get('instruction_round', 0)).exists()
    submitted = read_json(instruction_path(directory, meta)) if meta.get('awaiting_instruction') and not accepting else {}
    meta['instruction'] = submitted.get('instruction', meta.get('instruction', ''))
    camera = camera_path(directory)
    frame_version = str(camera.stat().st_mtime_ns) if camera else None
    from navgpt.robot.evaluation import evaluations
    return dict(meta=meta, calls=calls, notes=notes, state=state, history=history, result=result, evaluations=evaluations(directory),
                accepting_instruction=accepting,
                interruptible=interruptible, interrupt_pending=interrupt_pending,
                finished=bool(result), monitor_error=read_json(directory / 'monitor_error.json').get('error'),
                camera_version=frame_version, camera_file=camera.name if camera else None,
                tool_frame=bool(camera and camera.name != 'camera.jpg'), server_time=time.time())


def camera_path(directory):
    camera = directory / 'camera.jpg'
    if camera.is_file() and not camera.is_symlink():
        return camera
    # Older tasks may only have frames from tools.
    candidates = (directory / ('latest.'+ext) for ext in ('jpg', 'jpeg', 'png', 'webp'))
    return max((path for path in candidates if path.is_file() and not path.is_symlink()),
               key=lambda path: path.stat().st_mtime, default=None)


def body(run, task):
    endpoint = 'run/{}/task/{}'.format(quote(run, safe=''), quote(task, safe=''))
    # JSON must not terminate the script, even when run names come from disk.
    config = json.dumps(endpoint).replace('<', '\\u003c')
    return ('<style>'+CSS+'</style><div id="go2" data-testid="go2-monitor">'
            '<div class="gheading"><h2>Go2 任务观测</h2>'
            '<div><span id="gbattery" role="status" aria-label="Go2 电量">电量：未知</span> <span id="gstatus" role="status">连接中</span> <button id="gpause">暂停刷新</button></div></div>'
            '<p id="gerror" role="alert"></p><div class="ggrid">'
            '<div class="gstack">'
            '<section class="gpanel"><h3>已访问节点地点图</h3><p class="gmuted">odom 坐标 · x 启动时朝前，y 启动时朝左 · 单位：米</p>'
            '<label for="gmap-history">查看轨迹与关键帧 </label><select id="gmap-history" aria-label="选择当前或历史任务"></select>'
            '<p id="gmap-instruction" class="gmuted"></p>'
            '<svg id="gmap" viewBox="0 0 660 460" role="group" aria-label="已走路径和地点节点"></svg>'
            '<p class="glegend">蓝色：起点　橙色：地点节点　红色：当前位置　折线：已走路径</p>'
            '<div id="gnodes"></div><div id="gnode">点击节点查看详情和关键帧</div>'
            '<details id="gkeyframe-details" hidden><summary>'
            '<span class="gkeyframe-expand">展开关键帧</span><span class="gkeyframe-collapse">收起关键帧</span>'
            '</summary><a id="gkeyframe-link" target="_blank" rel="noopener"><img id="gkeyframe" alt="地点关键帧"></a></details>'
            '<p id="gkeyframe-status" class="gmuted" role="status"></p></section>'
            '<section class="gpanel"><h3>工具调用 <span id="gcount"></span></h3>'
            '<div id="gcalls" aria-live="polite"></div><details open><summary>调用详情</summary>'
            '<pre id="gdetail">选择一项查看参数与结果</pre></details></section></div>'
            '<div class="gstack">'
            '<form id="ginstruction-form" class="gpanel"><label for="ginstruction">用户指令</label>'
            '<p id="gactive-instruction" class="gmuted"></p>'
            '<textarea id="ginstruction" rows="3" maxlength="4000" readonly required></textarea>'
            '<div><button id="gsend" type="submit" hidden>提交指令</button> '
            '<button id="ginterrupt" type="button" hidden>终止当前指令</button> '
            '<button id="gfinish" type="button" hidden>结束会话</button></div>'
            '<span id="ginstruction-status" role="status"></span>'
            '</form>'
            '<section class="gpanel"><h3 id="glatest-label">Planner 最新回复</h3>'
            '<p id="glatest" role="status" aria-labelledby="glatest-label">等待 Planner 回复</p>'
            '<details open><summary id="gchat-label">Planner 对话记录</summary>'
            '<div id="gnotes" role="log" aria-labelledby="gchat-label"></div></details>'
            '<div id="gevaluations" role="region" aria-label="任务核实与报告"></div></section>'
            '<section class="gpanel"><h3>实时前向画面</h3>'
            '<div class="gcamera-controls"><label for="gcamera-size">画面大小</label>'
            '<input id="gcamera-size" type="range" min="40" max="100" step="5" value="75" aria-valuetext="75%">'
            '<span id="gcamera-size-value" aria-hidden="true">75%</span></div>'
            '<div id="gcamera-preview" class="gcamera"><img id="gcamera" alt="Go2 前向相机画面" hidden>'
            '<p id="gempty">等待相机画面</p></div><p id="gframeinfo" class="gmuted"></p>'
            '<div id="gpose"></div></section>'
            '</div></div></div><script>window.go2Endpoint='+config+';</script><script>'+JS+'</script>')


CSS = """
#go2{font-size:14px}#go2 h2{font-size:24px}#go2 h3{margin:0 0 14px;font-size:17px}
.gheading{display:flex;justify-content:space-between;align-items:center;gap:20px;margin-bottom:18px}
.ggrid,.gstack{display:grid;gap:16px;align-items:start}
.ggrid{grid-template-columns:minmax(0,1fr) minmax(0,2fr)}
.gpanel{padding:18px;background:#10151c;border:1px solid #27313e;border-radius:10px;min-width:0;align-self:start}
#go2 button{font:inherit;cursor:pointer;border:1px solid #354354;border-radius:6px;background:#192430;color:#e0e7ef;padding:8px 12px}
#go2 button:hover,#go2 button[aria-pressed=true]{border-color:#70b6ff;background:#203650}
#go2 #ginterrupt{border-color:#965252;color:#ffc0b9}
#gbattery{display:inline-block;margin:6px 8px 6px 0;color:#9bd9ad}#gbattery[data-low=true]{color:#ffb454}
#gstatus{padding:6px 10px;border-radius:6px;background:#192430}#gerror{color:#ffb454;white-space:pre-wrap}
.gmuted,.glegend{color:#99aabd;line-height:1.7}.glegend{font-size:13px}
#gcalls{max-height:20vh;overflow:auto;display:flex;flex-direction:column;gap:7px}
#gcalls button{text-align:left;width:100%}#gcalls small{display:block;color:#aab7c6;font-size:13px;margin-top:4px}
#gdetail{max-height:16vh;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px;line-height:1.6}
#glatest{max-height:18vh;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere;margin:0 0 10px;line-height:1.65}
#gnotes{display:flex;flex-direction:column;gap:10px;max-height:36vh;overflow:auto;margin-top:10px;color:#c1cddb;line-height:1.65}
.gmessage{align-self:flex-start;max-width:92%;min-width:0;padding:8px 11px;border-radius:4px 12px 12px;background:#192430;overflow-wrap:anywhere}
.gmessage-user{align-self:flex-end;border-radius:12px 4px 12px 12px;background:#203650}
.gmessage-error{color:#ffb454}.gmessage small{color:#aab7c6}.gmessage p{white-space:pre-wrap;margin:3px 0 0}
.gevaluation{border-top:1px solid #354354;margin-top:14px;padding-top:14px;overflow-wrap:anywhere}
.gevaluation p{white-space:pre-wrap;margin:6px 0}.gevaluation a{color:#8fcaff;margin-right:12px}
.gevaluation button{margin:6px 8px 0 0}
#ginstruction-form{display:grid;gap:7px}
#ginstruction-form>label{font-size:17px;font-weight:600}
#ginstruction{box-sizing:border-box;width:100%;resize:vertical;border:1px solid #354354;border-radius:6px;background:#0b1016;color:#e0e7ef;padding:8px;font:inherit}
#gsend{justify-self:start}#ginstruction-status{color:#ffb454}#ginstruction-status:empty{display:none}
#gmap{width:100%;background:#0b1016;border-radius:8px;border:1px solid #263342}#gmap text{font:13px ui-monospace,monospace;fill:#e4eaf2}
#gmap circle[data-node]{cursor:pointer}#gnodes{display:flex;flex-wrap:wrap;gap:6px;margin:12px 0;max-height:180px;overflow:auto}#gnode{white-space:pre-wrap;color:#ffcf82}
#gkeyframe-details{margin-top:10px}#gkeyframe-details summary{cursor:pointer}
#gkeyframe-details[open] .gkeyframe-expand,#gkeyframe-details:not([open]) .gkeyframe-collapse{display:none}
#gkeyframe{display:block;width:100%;max-height:360px;object-fit:contain;margin-top:10px;background:#080c11;border-radius:8px}#gkeyframe-status:empty{display:none}
.gcamera-controls{display:flex;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:12px}
#gcamera-size{width:min(160px,45%);accent-color:#70b6ff}
#gcamera-size-value{min-width:4ch;color:#99aabd;font-variant-numeric:tabular-nums}
.gcamera{position:relative;width:var(--camera-size,75%);box-sizing:border-box;margin-inline:auto;aspect-ratio:4/3;display:grid;place-items:center;background:#080c11;border-radius:8px;overflow:hidden;border:1px solid #263342}
#gcamera{position:absolute;inset:0;width:100%;height:100%;object-fit:contain}#gempty{color:#99aabd;padding:8px;text-align:center}#gpose{font-family:ui-monospace,monospace;line-height:1.8;white-space:pre-wrap}
@media(max-width:760px){.ggrid{grid-template-columns:minmax(0,1fr)}.gheading{align-items:flex-start;flex-direction:column}}
"""


JS = r"""
(()=>{
const $=id=>document.getElementById(id), endpoint=window.go2Endpoint;
let paused=false, data=null, selected=null, nodeId=null, version=null;
let instructionRound=null, submitting=false, submittedRound=null, chatCount=0, displayedFrame=null;
let interruptRound=null,pendingMessageId=null,pendingMessageText=null,chatVersion=null;
let evaluationVersion=null;const verifying=new Set();
let mapId='',displayedMapTask=null;
function mapState(){return (data?.history||[]).find(h=>h.task_id===mapId)?.state||data?.state||{}}
function detail(call){$('gdetail').textContent=JSON.stringify({sequence:call.sequence,tool:call.name,input:call.input,status:call.status,duration_s:call.duration,result:call.result},null,2);}
function selectNode(id){
 const changedNode=id!==nodeId;
 nodeId=id;
 const n=(mapState().places||[]).find(n=>n.id===id);
 $('gnode').textContent=n?`地点 ${n.id} · ${n.name||'未命名'} · ${n.kind||'place'}\n${n.caption||''}\n位置 [${n.xy.map(v=>Number(v).toFixed(2)).join(', ')}]`:'点击节点查看详情和关键帧';
 const details=$('gkeyframe-details'), link=$('gkeyframe-link'), image=$('gkeyframe'), status=$('gkeyframe-status');
 const src=n?.keyframe?endpoint+'/keyframe/'+encodeURIComponent(n.keyframe):null;
 if(src){
  image.alt=`地点 ${n.id} 的关键帧`;
  if(changedNode||!displayedFrame)details.open=true;
 }
 if(src===displayedFrame && src)return;
 displayedFrame=src;details.hidden=!src;
 status.textContent=src||!n?'':data.meta.save_frames===false?'此任务未开启画面记录':'此地点暂无已保存关键帧';
 if(src){link.href=src;image.src=src}
 else{image.removeAttribute('src');link.removeAttribute('href')}
}
function renderChat(d){
 const log=$('gnotes'), user=d.meta.initial_instruction || (d.accepting_instruction?'':d.meta.instruction);
 const latest=$('glatest');
 const reply=[...d.notes].reverse().find(note=>note.kind==='assistant_text');
 const replyText=reply?.text||'等待 Planner 回复';
 if(latest.textContent!==replyText)latest.textContent=replyText;
 const nearBottom=log.scrollHeight-log.scrollTop-log.clientHeight<30;
 function message(role,text,t){
  const bubble=document.createElement('article'), label=document.createElement('small'), body=document.createElement('p');
  bubble.className='gmessage'+(role.startsWith('用户')?' gmessage-user':role==='任务异常'?' gmessage-error':'');
  label.textContent=t==null?role:`${role} · ${Number(t).toFixed(1)} s`;
  body.textContent=text;bubble.append(label,body);log.append(bubble);
 }
 const nextChatVersion=JSON.stringify([user,d.notes,!!d.finished]);
 if(chatVersion!==nextChatVersion){
  chatVersion=nextChatVersion;
  log.replaceChildren();chatCount=0;
  if(user)message('用户',user);
 }
 const roles={driver_error:'任务异常',manual_takeover:'人工接管',user_instruction:'用户',user_message:'用户',user_message_pending:d.finished?'用户（会话已结束，未送达）':'用户（等待送达）',instruction_interrupted:'指令终止'};
 for(const note of d.notes.slice(chatCount))message(roles[note.kind]||'Planner',note.text,note.t);
 chatCount=d.notes.length;
 if(nearBottom)log.scrollTop=log.scrollHeight;
}
function renderEvaluations(d){
 const records=d.evaluations||[], signature=JSON.stringify(records);
 if(evaluationVersion===signature)return;
 evaluationVersion=signature;
 const container=$('gevaluations');container.replaceChildren();
 const verdict=value=>value===true?'成功':value===false?'失败':'未判定';
 for(const record of records){
  const round=record.instruction_round, card=document.createElement('article'), title=document.createElement('strong');
  card.className='gevaluation';title.textContent=`指令 ${round+1} · 任务核实与报告`;
  const instruction=document.createElement('p');instruction.textContent=record.instruction;
  const summary=document.createElement('p');
  summary.textContent=`Planner：${record.planner_ended?'已结束':'未显式结束'} · 判定${verdict(record.planner_success)}\n完成总时间：${record.completion_time_s==null?'未成功判定':record.completion_time_s.toFixed(2)+' s'}`;
  const status=document.createElement('p');status.setAttribute('role','status');card.append(title,instruction,summary,status);
  if(record.report_status==='unverified'){
   status.textContent='请核实本条指令的执行结果。最终成功需要 Planner 判定成功且用户核实成功。';
   const buttons=[];
   for(const success of [true,false]){
    const button=document.createElement('button');button.type='button';button.textContent=success?'成功':'失败';
    button.disabled=verifying.has(round);buttons.push(button);card.append(button);
    button.onclick=async()=>{
     if(verifying.has(round))return;
     verifying.add(round);for(const b of buttons)b.disabled=true;status.textContent='正在保存核实结果…';
     try{
      const response=await fetch(endpoint+'/verification',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({instruction_round:round,success})});
      const reply=await response.json();if(!response.ok)throw Error(reply.error||'核实提交失败');
      status.textContent='核实已保存，正在异步生成任务报告…';
     }catch(error){status.textContent=error.message;for(const b of buttons)b.disabled=false}
     finally{verifying.delete(round);evaluationVersion=null}
    };
   }
  }else if(record.report_status==='ready'){
   status.textContent=`用户核实：${verdict(record.verification.success)} · 最终结果：${verdict(record.success)}`;
   for(const [extension,label] of [['html','查看任务报告'],['json','查看评测 JSON']]){
    const link=document.createElement('a');link.textContent=label;link.href=endpoint+'/report/'+round+'.'+extension;link.target='_blank';link.rel='noopener';card.append(link);
   }
  }else if(record.report_status==='error'){
   status.textContent='报告生成失败：'+record.report_error;
   const retry=document.createElement('button');retry.type='button';retry.textContent='重新生成报告';
   retry.onclick=async()=>{
    retry.disabled=true;
    try{
     const response=await fetch(endpoint+'/verification',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({instruction_round:round,success:record.verification.success})});
     const reply=await response.json();if(!response.ok)throw Error(reply.error||'重试失败');
     status.textContent='正在重新生成报告…';evaluationVersion=null;
    }catch(error){status.textContent=error.message;retry.disabled=false}
   };card.append(retry);
  }else status.textContent='用户核实已保存，正在异步生成任务报告…';
  container.append(card);
 }
}
function svg(tag,attrs,text){let n=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const [k,v]of Object.entries(attrs))n.setAttribute(k,v);if(text!=null)n.textContent=text;return n}
function drawMap(s){
 const map=$('gmap');map.replaceChildren();const nodes=s.places||[],path=(s.trajectory||[]).filter(p=>Array.isArray(p)&&p.length>=2),pose=s.pose;
 const pts=[...path,...nodes.map(n=>n.xy),...(pose?[[pose.x,pose.y]]:[])].filter(p=>p.every(Number.isFinite));
 if(!pts.length){map.append(svg('text',{x:25,y:40},'等待已访问地点与里程计轨迹'));return}
 const xs=pts.map(p=>p[0]),ys=pts.map(p=>p[1]);const lx=Math.min(...xs),hx=Math.max(...xs),ly=Math.min(...ys),hy=Math.max(...ys);
 const span=Math.max(hx-lx,hy-ly,4),scale=370/(span+2),cx=(lx+hx)/2,cy=(ly+hy)/2,P=p=>[330+(p[0]-cx)*scale,230-(p[1]-cy)*scale];
 const grid=span<15?1:span<50?5:10;
 for(let x=Math.floor((lx-1)/grid)*grid;x<=hx+1;x+=grid){let a=P([x,ly-1]),b=P([x,hy+1]);map.append(svg('line',{x1:a[0],y1:a[1],x2:b[0],y2:b[1],stroke:'#1b2835'}))}
 for(let y=Math.floor((ly-1)/grid)*grid;y<=hy+1;y+=grid){let a=P([lx-1,y]),b=P([hx+1,y]);map.append(svg('line',{x1:a[0],y1:a[1],x2:b[0],y2:b[1],stroke:'#1b2835'}))}
 if(path.length)map.append(svg('polyline',{points:path.map(p=>P(p).join(',')).join(' '),fill:'none',stroke:'#70a5d8','stroke-width':2.5}));
 for(const n of nodes){const [x,y]=P(n.xy);let c=svg('circle',{cx:x,cy:y,r:n.id===0?8:10,fill:n.id===0?'#3884ff':'#a16d20',stroke:'#ffca74','stroke-width':2,'data-node':n.id,tabindex:0,role:'button','aria-label':`地点 ${n.id} ${n.name||''}`});c.append(svg('title',{},`${n.id}: ${n.name||n.kind||'地点'}`));c.onclick=()=>selectNode(n.id);c.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();selectNode(n.id)}};map.append(c,svg('text',{x:x+12,y:y-10},String(n.id)))}
 if(pose){const [x,y]=P([pose.x,pose.y]);map.append(svg('path',{d:'M14,0 L-9,-7 L-5,0 L-9,7 Z',fill:'#ff6c67',transform:`translate(${x},${y}) rotate(${-pose.yaw*180/Math.PI})`}))}
 map.append(svg('text',{x:20,y:440},`网格 ${grid} m · 仅显示实际访问轨迹与节点`));
}
function renderMap(){
 const history=data.history||[], select=$('gmap-history');
 if(mapId&&!history.some(h=>h.task_id===mapId))mapId='';
 select.replaceChildren();
 const current=document.createElement('option');current.value='';current.textContent='当前任务';select.append(current);
 for(const h of history){const option=document.createElement('option');option.value=h.task_id;option.textContent=`历史指令 ${h.instruction_round+1} · ${h.instruction||'已结束任务'}`;select.append(option)}
 select.value=mapId;select.hidden=!history.length;
 const historical=history.find(h=>h.task_id===mapId),s=mapState();
 const identity=historical?.task_id||s.task_id||'';
 if(identity!==displayedMapTask){nodeId=null;displayedFrame=null;displayedMapTask=identity}
 $('gmap-instruction').textContent=historical?'历史地图快照：'+historical.instruction:'';
 drawMap(s);
 const nl=$('gnodes');nl.replaceChildren();for(const n of s.places||[]){const b=document.createElement('button');b.type='button';b.textContent=`${n.id} ${n.name||n.kind||'地点'}`;b.onclick=()=>selectNode(n.id);nl.append(b)}
 selectNode(nodeId);
}
function render(d){
 data=d;const s=d.state||{},now=d.server_time,elapsed=s.recorded_at?Math.max(0,now-s.recorded_at):null;
 const stale=elapsed===null||elapsed>4||!!d.monitor_error;
 const input=$('ginstruction'), round=d.meta.instruction_round||0, send=$('gsend');
 const accepting=d.accepting_instruction&&submittedRound!==round;
 const chatting=d.interruptible&&d.meta.conversation_enabled&&!d.interrupt_pending;
 const manual=d.meta.takeover_reason||s.takeover_reason;
 const stopping=d.interruptible&&(d.interrupt_pending||interruptRound===round);
 if(accepting&&instructionRound!==round)input.value=(round?d.meta.resume_instruction:d.meta.instruction)||'';
 if(instructionRound!==round&&!accepting)input.value='';
 $('gactive-instruction').textContent=d.meta.instruction?'当前任务：'+d.meta.instruction:'';
 instructionRound=round;
 input.readOnly=!(accepting||chatting)||submitting;send.hidden=!(accepting||chatting);send.disabled=submitting;
 $('gfinish').hidden=!accepting||!round;$('gfinish').disabled=submitting;
 $('ginterrupt').hidden=!d.interruptible;$('ginterrupt').disabled=!!stopping;
 input.placeholder=chatting?'给 Planner 发送消息、要求或回答它的问题…':'请输入任务指令';
 send.textContent=chatting?'发送消息':manual?'提交指令并恢复自主':'发送指令';
 if(chatting)$('ginstruction-status').textContent=d.meta.awaiting_user?'Planner 正在等待你的回复':'可随时给 Planner 发送消息';
 else if(stopping)$('ginstruction-status').textContent='正在终止当前指令，等待停车确认。';
 else if(accepting&&round){
  const previous=d.meta.previous_instruction_interrupted?'上一条指令已终止':'上一条指令已结束';
  $('ginstruction-status').textContent=d.meta.resume_error||(manual?'请先停稳并松开遥控器，再输入新的任务指令。':previous+'，可以输入下一条。');
 }
 else if(!d.meta.awaiting_instruction)$('ginstruction-status').textContent='';
 $('gstatus').textContent=d.finished?'任务已结束':stopping?'正在终止指令':manual?'人工接管 · 自主导航已暂停':accepting?'等待输入指令':d.meta.awaiting_instruction?'正在处理提交':s.locked?'服务已锁定':d.meta.awaiting_user?'等待用户回复':d.interruptible?'指令执行中':s.ended?'指令已结束':s.cancelled?'任务已取消':stale?'观测未连接':'实时观测 · 每秒刷新';
 const battery=s.battery_percent,batteryAge=s.battery_age_s!=null&&elapsed!==null?s.battery_age_s+elapsed:null;
 const validBattery=Number.isFinite(battery)&&battery>=0&&battery<=100;
 $('gbattery').textContent=validBattery?`电量：${Math.round(battery)}%${d.finished?' · 任务结束时':stale||batteryAge===null||batteryAge>5?' · 数据已过期':''}`:'电量：未知';
 $('gbattery').setAttribute('data-low',String(validBattery&&battery<=20));
 $('gerror').textContent=[d.monitor_error,s.sensor_error,s.place_error,s.image_error,d.result.error].filter(Boolean).join('\n');
 $('gcount').textContent=`(${d.calls.length})`;const list=$('gcalls');const scroll=list.scrollTop;list.replaceChildren();
 if(!d.calls.length)list.textContent='等待工具调用';
 for(const c of [...d.calls].reverse()){const b=document.createElement('button');b.type='button';b.setAttribute('aria-pressed',String(c.id===(selected||(d.calls[d.calls.length-1]||{}).id)));const title=document.createElement('span');title.textContent=`#${c.sequence} ${c.name}`;const sub=document.createElement('small');sub.textContent=`${c.t.toFixed(1)} s · ${c.status}${c.duration!=null?' · '+c.duration+' s':''}`;b.append(title,sub);b.onclick=()=>{selected=c.id;detail(c);for(const x of list.children)x.setAttribute('aria-pressed',String(x===b))};list.append(b)}list.scrollTop=scroll;
 const call=d.calls.find(c=>c.id===selected)||d.calls[d.calls.length-1];if(call)detail(call);
 renderChat(d);renderEvaluations(d);renderMap();
 if(d.camera_version&&version!==d.camera_version){version=d.camera_version;$('gcamera').src=endpoint+'/camera?v='+encodeURIComponent(version)}
 $('gcamera').hidden=!d.camera_version;$('gempty').hidden=!!d.camera_version;
 if(!d.camera_version)$('gempty').textContent=d.meta.save_frames===false?'此任务未开启画面记录':d.finished?'没有已保存的画面':'等待相机画面';
 const age=s.frame_age_s!=null&&elapsed!==null?s.frame_age_s+elapsed:null;
 $('gframeinfo').textContent=d.tool_frame?'工具返回的历史画面（非连续相机流）':d.finished?'任务结束时的最后画面':age===null?'暂无有效新帧，显示最近保存的画面':`相机帧年龄：${age.toFixed(2)} s${s.frame_age_s>s.max_age_s||age>3?' · 画面已过期':''}`;
 $('gpose').textContent=s.pose?`x ${s.pose.x.toFixed(2)} m   y ${s.pose.y.toFixed(2)} m\n朝向 ${(s.pose.yaw*180/Math.PI).toFixed(1)}° · ${s.motion_active?'工具执行中':'静止 / 空闲'}\n${(s.places||[]).length} 个地点 · ${s.navigation_valid?'地点导航有效':'地点导航不可用'}`:'等待位姿';
}
$('gpause').onclick=()=>{paused=!paused;$('gpause').textContent=paused?'恢复刷新':'暂停刷新';$('gstatus').textContent=paused?'刷新已暂停':'正在恢复'};
$('gmap-history').onchange=event=>{mapId=event.currentTarget.value;nodeId=null;displayedFrame=null;renderMap()};
$('gcamera-size').oninput=event=>{
 const slider=event.currentTarget, size=slider.value+'%';
 $('gcamera-preview').style.setProperty('--camera-size',size);
 $('gcamera-size-value').textContent=size;
 slider.setAttribute('aria-valuetext',size);
};
$('gkeyframe').onerror=()=>{$('gkeyframe-details').hidden=true;$('gkeyframe-status').textContent='关键帧读取失败'};
async function submitInstruction(finish){
 const round=data?.meta.instruction_round||0;
 const chatting=!finish&&data?.interruptible&&data.meta.conversation_enabled&&!data.interrupt_pending;
 if((!data?.accepting_instruction&&!chatting)||submitting||(!chatting&&submittedRound===round))return;
 const input=$('ginstruction'), button=$('gsend'), finishButton=$('gfinish'), status=$('ginstruction-status');
 const instruction=input.value.trim();
 if(!finish&&!instruction){status.textContent='请输入任务指令';return}
 submitting=true;button.disabled=true;finishButton.disabled=true;input.readOnly=true;status.textContent='';
 try{
  if(chatting&&instruction!==pendingMessageText){pendingMessageId=null;pendingMessageText=instruction}
  const payload=chatting?{text:instruction,instruction_round:round,message_id:pendingMessageId||(pendingMessageId=Array.from(crypto.getRandomValues(new Uint8Array(16)),v=>v.toString(16).padStart(2,'0')).join(''))}:finish?{finish:true,instruction_round:round}:{instruction,instruction_round:round};
  const response=await fetch(endpoint+(chatting?'/message':'/instruction'),{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
  const reply=await response.json();
  if(!response.ok)throw Error(reply.error||'提交失败');
  if(chatting){input.value='';pendingMessageId=null;status.textContent='消息已发送，等待 Planner 处理';return}
  submittedRound=round;button.hidden=true;finishButton.hidden=true;
  status.textContent=finish?'正在结束会话':'指令已提交，正在准备执行';
  if(!round)renderChat({...data,accepting_instruction:false,meta:{...data.meta,instruction}});
 }catch(e){status.textContent=e.message;input.readOnly=false;button.disabled=false;finishButton.disabled=false}
 finally{submitting=false;if(chatting){input.readOnly=false;button.disabled=false}}
}
$('ginstruction-form').onsubmit=event=>{event.preventDefault();return submitInstruction(false)};
$('gfinish').onclick=()=>submitInstruction(true);
$('ginterrupt').onclick=async()=>{
 const round=data?.meta.instruction_round||0;
 if(!data?.interruptible||data.interrupt_pending||interruptRound===round)return;
 interruptRound=round;
 const button=$('ginterrupt'), status=$('ginstruction-status');
 button.disabled=true;status.textContent='正在终止当前指令，等待停车确认。';
 try{
  const response=await fetch(endpoint+'/interrupt',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({instruction_round:round})});
  const reply=await response.json();
  if(!response.ok)throw Error(reply.error||'提交终止请求失败');
 }catch(e){interruptRound=null;button.disabled=false;status.textContent=e.message}
};
$('gcamera').onerror=()=>{$('gcamera').hidden=true;$('gempty').hidden=false;$('gempty').textContent='画面读取失败，等待下次更新'};
async function tick(){try{if(!paused){const response=await fetch(endpoint+'/data',{cache:'no-store'});if(!response.ok)throw Error('观测接口 '+response.status);const d=await response.json();if(!paused)render(d)}}catch(e){if(!paused){$('gstatus').textContent='观测连接中断';$('gerror').textContent=e.message}}finally{setTimeout(tick,1000)}}tick();
})();
"""
