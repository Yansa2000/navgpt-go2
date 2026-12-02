"""Go2-only stdio server, independent of simulation and ablation state."""
from collections import Counter
from io import BytesIO
import json
import os
from pathlib import Path
import time

from mcp.server.fastmcp import FastMCP
from PIL import Image

from navgpt.robot.policy import DEFAULT_TOOL_TIMEOUT_S
from navgpt.timing import requests
from navgpt.planner.tools.frame_store import save_frame
from navgpt.planner.tools.go2_tools import register


def main():
    server = FastMCP('env')
    url = os.environ['NAVGPT_SERVER_URL'].rstrip('/')
    timeout = float(os.environ.get('NAVGPT_GO2_TOOL_TIMEOUT_S', DEFAULT_TOOL_TIMEOUT_S))
    live = Path(os.environ['NAVGPT_LIVE_DIR']) if os.environ.get('NAVGPT_LIVE_DIR') else None
    counts = Counter()
    observations = 0
    started = time.monotonic()

    def call(name, inputs):
        reply = requests.post(url + '/call/' + name, json={'inputs': inputs},
                              timeout=timeout, proxies={'http': '', 'https': ''})
        if not reply.ok:
            raise RuntimeError(reply.json().get('error', 'Robot HTTP ' + str(reply.status_code)))
        return reply.json()['outputs']

    def enter(name):
        counts[name] += 1

    def frame(data, name):
        nonlocal observations
        observations += 1
        if live is None:
            return
        live.mkdir(parents=True, exist_ok=True)
        encoded = BytesIO()
        with Image.open(BytesIO(data)) as image:
            image.convert('RGB').save(encoded, format='JPEG', quality=88)
        filename = f'obs_{observations:04d}_step000.jpg'
        save_frame(live / filename, encoded.getvalue())
        save_frame(live / 'latest.jpg', encoded.getvalue())
        with (live / 'frames.jsonl').open('a') as log:
            log.write(json.dumps(dict(obs=observations, file=filename, step=0, tool=name,
                                      call=counts[name], label=name, kind='view',
                                      t=round(time.monotonic()-started, 1))) + '\n')

    register(server, call, enter, frame, enable_vla=os.environ.get('NAVGPT_CONDITION') == 'go2_vla')
    server.run()


if __name__ == '__main__':
    main()
