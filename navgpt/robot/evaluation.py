"""Per-instruction Go2 measurements and user-verified, asynchronous reports."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import contextvars
from datetime import datetime, timezone
import html
import json
import math
import threading
import time

from navgpt.planner.runner import EventSink
from navgpt.planner.request_trace import execution_status
from .monitor import atomic_write


def read_json(path):
    try:
        value = json.loads(path.read_bytes())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def stats(values):
    values = [float(v) for v in values if type(v) in (int, float) and math.isfinite(v) and v >= 0]
    return dict(count=len(values), mean_s=sum(values)/len(values) if values else None,
                min_s=min(values) if values else None, max_s=max(values) if values else None)


def payloads(value):
    # Provider adapters sometimes wrap the MCP text content in another JSON object.
    if isinstance(value, str):
        try:
            yield from payloads(json.loads(value))
        except ValueError:
            pass
    elif isinstance(value, list):
        for item in value:
            yield from payloads(item)
    elif isinstance(value, dict):
        yield value
        for key in ('content', 'texts', 'text'):
            if key in value:
                yield from payloads(value[key])


class EvaluationSink(EventSink):
    """Use the same provider event vocabulary as simulation, scoped to one instruction."""
    def __init__(self, path):
        super().__init__(path)
        self.evaluation = None
        self._scope = contextvars.ContextVar('go2_instruction_evaluation', default=None)

    @contextmanager
    def instruction_scope(self):
        token = self._scope.set(self.evaluation)
        try:
            yield
        finally:
            self._scope.reset(token)

    def stale_scope(self):
        owner = self._scope.get()
        return owner is not None and owner is not self.evaluation

    def begin_instruction(self, round_number, instruction, runtime, submitted=None, **context):
        submitted = submitted or {}
        self.last_step_result = None
        self.api_error = None
        if self._timing_wait is not None:
            self._timing_wait.finish()
            self._timing_wait = None
        self.evaluation = InstructionEvaluation(
            round_number, instruction, runtime, submitted.get('submitted_at', time.time()),
            submitted.get('submitted_monotonic', time.perf_counter()), context)
        self.emit('instruction_started', dict(instruction=instruction, instruction_round=round_number))

    def emit(self, kind, payload):
        if self.stale_scope():
            return  # A provider finishing cancellation cannot contaminate the next instruction.
        if self.evaluation is not None:
            payload = dict(payload, instruction_round=self.evaluation.round_number)
            self.evaluation.observe(kind, payload)
        super().emit(kind, payload)

    def mark_first_stream_delta(self, source):
        if not self.stale_scope():
            super().mark_first_stream_delta(source)

    def finish_instruction(self, directory, outcome=None, error=None, stop=None):
        evaluation = self.evaluation
        if evaluation is None:
            return
        no_progress = (stop or {}).get('task_no_progress_count')
        if type(no_progress) is int:
            evaluation.no_progress = max(evaluation.no_progress, no_progress)
        self.evaluation = None
        record = evaluation.finish(outcome, error)
        atomic_write(directory / f'evaluation-{evaluation.round_number}.json',
                     json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False).encode())
        return record


class InstructionEvaluation:
    def __init__(self, round_number, instruction, runtime, submitted_at, started, context):
        self.round_number, self.instruction, self.runtime = round_number, instruction, runtime
        self.submitted_at, self.started, self.context = submitted_at, started, context
        self.calls, self.requests, self.windows = {}, [], []
        self.input_evidence, self.response_evidence, self.session_inputs = [], [], []
        self.window_started = None
        self.last_response_at = None
        self.pending = set()
        self.usage = {}
        self.ended, self.planner_success, self.judged_at, self.completion_s = False, None, None, None
        self.inference_times, self.model_times = [], []
        self.vla_requests = self.no_progress = 0
        self.motion_actions = {}

    def close_window(self, now):
        if self.window_started is not None:
            self.windows.append(max(0., now-self.window_started))
            self.window_started = None
        self.last_response_at = None

    def observe(self, kind, event):
        now = time.perf_counter()
        if kind == 'action_result':
            action_id = event['action_id']
            self.motion_actions[action_id] = dict(event)
            for call in self.calls.values():
                if call.get('action_id') == action_id:
                    call['execution_status'] = event['status']
                    call['failed'] = event['status'] != 'succeeded'
        elif kind == 'session_inputs':
            self.session_inputs.append(event)
        elif kind == 'planner_input':
            self.input_evidence.append(dict(event, file='planner_inputs/' + event['request_id'] + '.json'))
        elif kind == 'planner_response':
            self.response_evidence.append(event)
        elif kind in ('system_init', 'planner_response_start') and self.window_started is None and not self.pending:
            self.window_started = now
        elif kind == 'planner_request':
            self.requests.append(event['duration_s'])
        elif kind == 'planner_usage':
            self.usage = event.get('usage') or self.usage
        elif kind in ('assistant_text', 'thinking') and event.get('text'):
            self.last_response_at = now
        elif kind == 'tool_use':
            self.close_window(now)
            identity = event.get('id')
            self.pending.add(identity)
            self.calls[identity] = dict(name=str(event.get('name', '')).rsplit('__', 1)[-1],
                                        started=now, input=event.get('input') or {}, failed=None, duration_s=None,
                                        request_id=event.get('request_id'), returned_texts=None,
                                        transport_status='pending', execution_status='unknown')
        elif kind == 'tool_result':
            identity = event.get('tool_use_id')
            call = self.calls.get(identity)
            if call is None or call['duration_s'] is not None:
                return
            self.pending.discard(identity)
            call['duration_s'] = max(0., now-call['started'])
            data = list(payloads(event.get('texts', [])))
            call['returned_texts'] = event.get('texts', [])
            call['transport_status'] = 'error' if event.get('is_error') or any(item.get('isError') for item in data) else 'returned'
            call['execution_status'] = execution_status(data, event.get('is_error'))
            call['failed'] = bool(event.get('is_error') or any(
                item.get('isError') or item.get('error') or
                item.get('status') in ('failed', 'blocked', 'partial', 'cancelled', 'busy') or
                item.get('stop_confirmed') is False or item.get('arrived') is False for item in data))
            # Read top-level motion telemetry once; do not count nested summaries twice.
            receipt = next((item for item in data if item.get('status') == 'running' and 'action_id' in item), None)
            if receipt is not None:
                call['action_id'] = receipt['action_id']
                call['execution_status'] = 'running'
            motion = next((item for item in data if 'no_progress_count' in item), None)
            if motion is not None:
                self.no_progress += motion['no_progress_count']
            elif any(item.get('stalled') or 'no turn progress' in str(item.get('reason', '')) or
                     'no forward progress' in str(item.get('reason', '')) or
                     'no lateral progress' in str(item.get('reason', '')) for item in data):
                self.no_progress += 1
            inference = next((item for item in data if 'vla_request_count' in item), None)
            if inference is not None:
                self.vla_requests += inference['vla_request_count']
                self.inference_times.extend(inference.get('vla_inference_times_s', []))
                self.model_times.extend(inference.get('vla_model_times_s', []))
            if call['name'] == 'terminate_episode' and not self.ended and not call['failed']:
                terminal = next((item for item in data if item.get('ended') is True
                                 and item.get('stop_confirmed') is True), None)
                if terminal is not None:
                    self.ended = True
                    verdict = call['input'].get('success')
                    self.planner_success = verdict if type(verdict) is bool else None
                    # A rejected or contradictory server verdict cannot grant success.
                    if self.planner_success is True and terminal.get('success') is not True:
                        self.planner_success = None
                    self.judged_at = time.time()
                    if self.planner_success is True:
                        self.completion_s = max(0., now-self.started)
            if not self.pending:
                self.window_started = now
                self.last_response_at = None

    def finish(self, outcome=None, error=None):
        now = time.perf_counter()
        # SDKs do not expose individual HTTP retries. Report observable response windows,
        # ending the final window at its last content event, before SDK shutdown.
        if self.last_response_at is not None:
            self.close_window(self.last_response_at)
        outcome = outcome or {}
        usage = (self.usage if self.runtime == 'openai_compatible' and self.requests
                 else outcome.get('usage') or self.usage)
        keys = ('input_tokens', 'output_tokens', 'cache_read_input_tokens', 'cache_creation_input_tokens')
        tokens = {key: usage.get(key) for key in keys}
        present = [v for v in tokens.values() if type(v) in (int, float)]
        tokens['total_tokens'] = sum(present) if all(type(tokens[key]) in (int, float)
                                                    for key in ('input_tokens', 'output_tokens')) else None
        tools = {name: dict(count=0, failures=0, incomplete=0, durations=[])
                 for name in self.context.get('enabled_tools', [])}
        for call in self.calls.values():
            entry = tools.setdefault(call['name'], dict(count=0, failures=0, incomplete=0, durations=[]))
            entry['count'] += 1
            entry['failures'] += call['failed'] is not False
            entry['incomplete'] += call['duration_s'] is None
            if call['duration_s'] is not None:
                entry['durations'].append(call['duration_s'])
        for name, entry in tools.items():
            entry['timing'] = stats(entry.pop('durations'))
            asynchronous = any(call.get('action_id') is not None and call['name'] == name for call in self.calls.values())
            entry['timing_source'] = 'async_receipt' if asynchronous else 'operation_response'
            if asynchronous:
                entry['motion_timing'] = stats(action['finished_monotonic'] - action['started_monotonic']
                    for action in self.motion_actions.values() if action['tool'] == name)
        exact = self.runtime == 'openai_compatible'
        requests = self.requests if exact else self.windows
        session_error = error or outcome.get('error')
        subtype = outcome.get('subtype')
        session_status = ('error_end' if session_error else 'limited_end'
                          if subtype in ('error_max_turns', 'error_max_budget_usd') else 'normal_end'
                          if subtype == 'success' else 'error_end' if subtype else 'unknown_end')
        call_evidence = [dict(id=identity, **{key: value for key, value in call.items() if key != 'started'},
                              started_after_s=max(0., call['started'] - self.started))
                         for identity, call in self.calls.items()]
        return dict(schema_version=1, instruction_round=self.round_number, instruction=self.instruction,
                    runtime=self.runtime, **self.context, submitted_at=self.submitted_at,
                    finished_at=time.time(), completed=True,
                    planner_ended=self.ended, planner_success=self.planner_success,
                    planner_judged_at=self.judged_at, completion_time_s=self.completion_s,
                    execution_time_s=max(0., now-self.started),
                    session=dict(ended=True, status=session_status, subtype=subtype, error=session_error),
                    tool_call_evidence=call_evidence,
                    planner_evidence=dict(input_capture='exact_request' if exact else 'sdk_internal_unavailable',
                                          session_inputs=self.session_inputs, requests=self.input_evidence,
                                          responses=self.response_evidence, event_file='task.jsonl',
                                          verification_file=f'verification-{self.round_number}.json',
                                          report_file=f'report-{self.round_number}.json'),
                    planner_requests=dict(count=len(requests), timing=stats(requests),
                                          source='http_round_trip' if exact else 'sdk_response_window'),
                    motion_actions=list(self.motion_actions.values()),
                    vla_requests=self.vla_requests, vla_inference=stats(self.inference_times),
                    vla_model=stats(self.model_times), tools=tools, tool_calls_total=len(self.calls),
                    no_progress_count=self.no_progress, planner_tokens=tokens,
                    error=error or outcome.get('error'))


_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix='go2-report')
_jobs = set()
_jobs_lock = threading.Lock()


def schedule_report(directory, round_number):
    """Bounded background workers; verification remains durable across viewer restarts."""
    key = (str(directory), round_number)
    with _jobs_lock:
        if key in _jobs or (directory / f'report-{round_number}.json').is_file():
            return
        _jobs.add(key)

    def generate():
        try:
            evaluation = read_json(directory / f'evaluation-{round_number}.json')
            verification = read_json(directory / f'verification-{round_number}.json')
            success = (evaluation.get('planner_ended') is True and evaluation.get('planner_success') is True
                       and verification.get('success') is True)
            report = dict(evaluation, verification=verification, success=success, generated_at=time.time())
            atomic_write(directory / f'report-{round_number}.html', render_report(report).encode())
            # JSON is the commit marker: the HTML link is ready when this file appears.
            atomic_write(directory / f'report-{round_number}.json',
                         json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False).encode())
            (directory / f'report-error-{round_number}.json').unlink(missing_ok=True)
        except Exception as exc:
            atomic_write(directory / f'report-error-{round_number}.json', json.dumps(dict(error=str(exc))).encode())
        finally:
            with _jobs_lock:
                _jobs.discard(key)

    _executor.submit(generate)


def submit_verification(directory, round_number, success):
    from navgpt.planner.go2view import write_submission
    if type(round_number) is not int or round_number < 0 or type(success) is not bool:
        raise ValueError('需要指令轮次和成功或失败的核实结果')
    evaluation = read_json(directory / f'evaluation-{round_number}.json')
    if evaluation.get('completed') is not True:
        raise FileExistsError('这条指令尚未结束，暂不能核实')
    path = directory / f'verification-{round_number}.json'
    try:
        write_submission(path, dict(success=success, verified_at=time.time(), instruction_round=round_number))
    except FileExistsError:
        if read_json(path).get('success') is not success:
            raise FileExistsError('这条指令已核实，不能覆盖原结果') from None
    schedule_report(directory, round_number)


def evaluations(directory):
    records = []
    for path in directory.glob('evaluation-*.json'):
        suffix = path.stem.removeprefix('evaluation-')
        if not suffix.isdigit() or path.is_symlink():
            continue
        record = read_json(path)
        if record.get('completed') is not True:
            continue
        number = int(suffix)
        verification = read_json(directory / f'verification-{number}.json')
        report = read_json(directory / f'report-{number}.json')
        error = read_json(directory / f'report-error-{number}.json').get('error')
        if verification and not report and not error:
            schedule_report(directory, number)
        records.append(dict(record, verification=verification, success=report.get('success'),
                            report_status='ready' if report else 'error' if error else 'pending' if verification else 'unverified',
                            report_error=error))
    return sorted(records, key=lambda row: row['instruction_round'])


def render_report(record):
    escape = lambda value: html.escape(str(value))
    number = lambda value: '未取得' if value is None else f'{value:.3f}'
    verdict = lambda value: '成功' if value is True else '失败' if value is False else '未判定'
    timing_rows = [
        ('Planner 请求', record['planner_requests']['timing']),
        ('VLA 推理（预处理与模型，服务端）', record['vla_inference']),
        ('VLA 模型执行（含输入传输和输出回传）', record['vla_model']),
    ]
    timing_rows.extend((name, tool['timing']) for name, tool in sorted(record['tools'].items()))
    rows = ''.join('<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>'.format(
        escape(name), timing['count'], number(timing['mean_s']), number(timing['min_s']), number(timing['max_s']))
        for name, timing in timing_rows)
    tool_rows = ''.join(f'<tr><td>{escape(name)}</td><td>{tool["count"]}</td>'
                        f'<td>{tool["failures"]}</td><td>{tool["incomplete"]}</td></tr>'
                        for name, tool in sorted(record['tools'].items()))
    tokens = record['planner_tokens']
    token_labels = dict(input_tokens='输入（不含缓存）', output_tokens='输出', cache_read_input_tokens='缓存读取',
                        cache_creation_input_tokens='缓存创建', total_tokens='总计')
    token_rows = ''.join(f'<tr><td>{label}</td><td>{escape(tokens[key]) if tokens[key] is not None else "未取得"}</td></tr>'
                         for key, label in token_labels.items())
    request_note = ('实际 HTTP 请求往返，包含失败请求和重试。' if record['planner_requests']['source'] == 'http_round_trip'
                    else 'SDK 可观测的请求至响应窗口；内部 HTTP 重试不可见，不等同于服务端请求计数。')
    submitted_at = datetime.fromtimestamp(record['submitted_at'], timezone.utc).isoformat()
    return f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Go2 指令 {record['instruction_round'] + 1} 任务报告</title>
<style>body{{font:16px/1.7 system-ui,sans-serif;max-width:1000px;margin:40px auto;padding:0 20px;color:#192430}}
table{{border-collapse:collapse;width:100%;margin:16px 0}}th,td{{border:1px solid #ccd5df;padding:8px;text-align:left}}th{{background:#eef3f8}}p{{white-space:pre-wrap;overflow-wrap:anywhere}}</style>
<h1>Go2 任务报告 · 指令 {record['instruction_round'] + 1}</h1>
<p>{escape(record['instruction'])}</p><p>模型：{escape(record.get('model', ''))} · 后端：{escape(record['runtime'])}
VLA：{'启用' if record.get('vla_enabled') else '禁用'} · 提交时间：{escape(submitted_at)}（UTC）</p>
<h2>任务结果：{verdict(record['success'])}</h2>
<p>Planner 显式结束：{'是' if record['planner_ended'] else '否'}
Planner 判定：{verdict(record['planner_success'])} · 用户核实：{verdict(record['verification']['success'])}
完成总时间：{number(record['completion_time_s'])} 秒（指令提交至 Planner 成功终止并确认停稳）
执行至结束：{number(record['execution_time_s'])} 秒</p>
<h2>调用耗时（秒）</h2><table><tr><th>项目</th><th>计时样本数</th><th>平均</th><th>最小</th><th>最大</th></tr>{rows}</table>
<h2>次数</h2><p>工具调用总次数：{record['tool_calls_total']} · Planner 请求次数：{record['planner_requests']['count']}
无进展次数：{record['no_progress_count']} · VLA 预测请求次数：{record['vla_requests']}</p>
<table><tr><th>工具</th><th>调用次数</th><th>失败次数</th><th>其中未返回</th></tr>{tool_rows}</table>
<h2>Planner token</h2><table><tr><th>项目</th><th>token 数</th></tr>{token_rows}</table>
<h2>统计口径</h2><p>最终成功必须同时满足 Planner 显式结束、Planner 判定成功、用户核实成功。
完成总时间不含用户核实、报告生成和 Planner 终止后的总结；未成功判定时不填完成时间，另保留执行至结束时间。
{request_note}
工具耗时为调用至返回的完整时间；失败含 failed、blocked、partial、cancelled、busy、MCP 错误及未返回调用。
无进展统计控制器平移或转向的无进展超时，包含 VLA 内部恢复后继续执行的事件。
VLA 推理不含网络、服务端排队和机器人移动；模型执行为其子项，不能重复相加。缺少遥测时标为未取得。
token 来自提供方 usage；缓存读取和创建独立计入总计，输出已包含的 reasoning token 不重复累计。
错误：{escape(record.get('error') or '无')}</p></html>'''
