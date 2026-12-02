"""Durable browser messages shared by Go2 planner backends."""
import asyncio
import json
from pathlib import Path
import re
import time
import uuid


def submit_message(directory, text, round_number, message_id=None):
    from .go2view import MAX_INSTRUCTION_LENGTH, read_json, write_submission
    if not isinstance(text, str) or not 0 < len(text.strip()) <= MAX_INSTRUCTION_LENGTH:
        raise ValueError('请输入 1–4000 字的消息')
    if type(round_number) is not int or round_number < 0:
        raise ValueError('指令轮次无效')
    identity = message_id or uuid.uuid4().hex
    if not isinstance(identity, str) or not re.fullmatch(r'[a-f0-9]{32}', identity):
        raise ValueError('消息标识无效')
    folder = directory / f'messages-{round_number}'
    folder.mkdir(exist_ok=True)
    path = folder / f'{identity}.json'
    payload = dict(id=identity, text=text.strip(), instruction_round=round_number)
    if path.exists():
        saved = read_json(path)
        if any(saved.get(k) != v for k, v in payload.items()):
            raise FileExistsError('消息标识已使用')
        return identity
    meta = read_json(directory / 'task.json')
    if (meta.get('instruction_running') is not True or not meta.get('conversation_enabled')
            or round_number != meta.get('instruction_round', 0)
            or read_json(directory / 'result.json')):
        raise FileExistsError('当前会话不接受执行中消息，请等待输入下一条指令')
    payload['submitted_at'] = time.time()
    try:
        write_submission(path, payload)
    except FileExistsError:
        saved = read_json(path)
        if any(saved.get(k) != v for k, v in payload.items() if k != 'submitted_at'):
            raise FileExistsError('消息标识已使用')
    return identity


class ConversationInbox:
    def __init__(self, directory, round_number, sink, meta):
        self.directory, self.round, self.sink, self.meta = directory, round_number, sink, meta
        self.folder = directory / f'messages-{round_number}'
        self.folder.mkdir(exist_ok=True)

    def poll(self):
        from .go2view import read_json
        pending = [read_json(p) for p in self.folder.glob('*.json')
                   if not p.with_suffix('.delivered').exists()]
        return min((p for p in pending if p.get('id') and p.get('text')),
                   key=lambda p: (p['submitted_at'], p['id']), default=None)

    def acknowledge(self, message):
        (self.folder / (message['id'] + '.delivered')).touch()
        self.sink.emit('user_message', dict(text=message['text'], message_id=message['id']))
        self.waiting(False)

    def waiting(self, value):
        from navgpt.robot.monitor import atomic_write
        if self.meta.get('awaiting_user') != value:
            self.meta['awaiting_user'] = value
            atomic_write(self.directory / 'task.json', json.dumps(self.meta).encode())

    async def receive(self, *, waiting=False):
        if waiting:
            self.waiting(True)
        while True:
            message = self.poll()
            if message:
                return message
            await asyncio.sleep(.1)


async def steer_messages(turn, inbox):
    """Leave unacknowledged input durable if a turn completes during steering."""
    while True:
        message = await inbox.receive()
        try:
            await turn.steer(message['text'])
        except asyncio.CancelledError:
            raise
        except Exception:
            # The active turn may have completed. Deliver through the next turn.
            return
        inbox.acknowledge(message)


async def forward_queries(client, inbox, queued):
    while True:
        message = await inbox.receive()
        await client.query(message['text'])
        inbox.acknowledge(message)
        queued.append(message['id'])
