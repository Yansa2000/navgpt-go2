"""Read-only robot-side observation, including the real local HTTP endpoint."""
import base64
import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from io import BytesIO
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from urllib.error import HTTPError
from urllib.request import build_opener, ProxyHandler

urlopen = build_opener(ProxyHandler({})).open
from unittest.mock import Mock, patch

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest('requires Go2 environment')
from PIL import Image
from tests.test_go2_robot import config, frame, FakeSDK
from navgpt.robot.sensors import Sensors, Pose
from navgpt.robot.go2 import Controller
from navgpt.robot.api import Robot, make_server
from navgpt.robot import monitor


class MonitorTests(unittest.TestCase):
    def setUp(self):
        cfg=config();cfg['heartbeat_timeout_s']=60
        self.sensors=Sensors()
        self.sensors.frame=frame()
        self.sensors.pose=Pose(0,0,0,time.monotonic(),'odom')
        self.sdk=FakeSDK(self.sensors);self.addCleanup(self.sdk.close)
        self.sdk.close()  # Freeze independent feedback while checking cached read-only access.
        self.controller=Controller(self.sdk,self.sensors,cfg)
        self.robot=Robot(self.controller,self.sensors);self.addCleanup(self.robot.close)
        self.robot.call('go2__begin_task', {'task_id': 'task1'})

    def test_monitor_returns_cached_battery(self):
        self.sdk.battery_snapshot = Mock(return_value=dict(battery_percent=68, battery_age_s=1.5))
        state = self.robot.monitor('task1', image=False)
        self.assertEqual(state['battery_percent'], 68)
        self.assertEqual(state['battery_age_s'], 1.5)

    def test_monitor_checks_image_availability_without_changing_cached_graph(self):
        self.robot.places.associate(dict(x=0, y=0, frame_id='odom'), 42)
        state = self.wait_for_map()
        self.assertFalse(state['places'][0]['has_image'])
        self.assertFalse(self.robot.observe_node()['places'][0]['has_image'])
        cached = self.robot.monitor_cache[3]['places'][0]
        self.assertTrue(cached['has_image'])
        image = Path(self.robot.evidence_directory.name) / '42.png'
        Image.new('RGB', (2, 2)).save(image)
        self.robot.pinned_evidence[42] = dict(location=image)
        self.assertTrue(self.robot.monitor('task1', image=False)['places'][0]['has_image'])
        self.assertTrue(self.robot.observe_node()['places'][0]['has_image'])
        image.unlink()
        self.assertFalse(self.robot.monitor('task1', image=False)['places'][0]['has_image'])

    def wait_for_map(self):
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            state = self.robot.monitor('task1', image=False)
            if state['place_map_age_s'] is not None:
                return state
            time.sleep(.01)
        self.fail('background place map was not published')

    def test_monitor_reads_stale_cached_frame_without_capture_motion_or_heartbeat(self):
        self.wait_for_map()
        before=(len(self.sdk.moves),self.sdk.stops,self.controller.last_heartbeat,
                len(self.robot.evidence),len(self.robot.places.path))
        with patch.object(self.sensors,'fresh',side_effect=AssertionError('must use cached sensors')):
            state=self.robot.monitor('task1')
        after=(len(self.sdk.moves),self.sdk.stops,self.controller.last_heartbeat,
               len(self.robot.evidence),len(self.robot.places.path))
        self.assertEqual(before,after)
        self.assertEqual(state['trajectory'],[[0,0]])
        self.assertEqual(state['places'][0]['id'],0)
        self.assertEqual(Image.open(BytesIO(base64.b64decode(state['rgb']))).format,'JPEG')
        self.assertNotIn('rgb',self.robot.monitor('task1',image=False))
        with self.assertRaises(ValueError):self.robot.monitor('old-task')
        with self.sensors.lock:self.sensors.frame=None
        self.assertIsNone(self.robot.monitor('task1')['frame_age_s'])

    def test_monitor_keeps_returning_fresh_sensors_while_place_graph_is_busy(self):
        entered, release = threading.Event(), threading.Event()
        original = self.robot.places.graph

        def delayed(path):
            entered.set()
            release.wait(2)
            return original(path)

        with patch.object(self.robot.places, 'graph', side_effect=delayed) as graph:
            self.robot.monitor('task1', image=False)
            self.assertTrue(entered.wait(1))
            try:
                now = time.monotonic()
                with self.sensors.lock:
                    self.sensors.frame = replace(self.sensors.frame, received=now)
                    self.sensors.pose = replace(self.sensors.pose, x=.1, received=now)
                with ThreadPoolExecutor(max_workers=1) as pool:
                    snapshot = pool.submit(self.robot.monitor, 'task1').result(timeout=.5)
                self.assertEqual(snapshot['frame_received'], now)
                self.assertEqual(snapshot['pose']['x'], .1)
                self.assertIn('rgb', snapshot)
                self.assertIsNone(snapshot['place_map_age_s'])
                self.assertEqual(graph.call_count, 1)
            finally:
                release.set()
            self.assertEqual(self.wait_for_map()['trajectory'], [[0, 0]])
            self.robot.places.invalidate('odometry invalidated')
            invalid = self.robot.monitor('task1', image=False)
            self.assertFalse(invalid['navigation_valid'])
            self.assertEqual(invalid['place_error'], 'odometry invalidated')
            self.assertIsNone(invalid['places'][0]['route'])

    def test_http_is_read_only_and_rejects_wrong_task(self):
        keyframe = Path(self.robot.evidence_directory.name) / '0.png'
        Image.new('RGB', (2, 2)).save(keyframe)
        self.robot.evidence[0] = dict(location=keyframe)
        self.robot.places.associate(dict(x=0, y=0, frame_id='odom'), 0)
        self.wait_for_map()
        server=make_server(self.robot,'127.0.0.1',0)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            base='http://127.0.0.1:'+str(server.server_port)
            with urlopen(base+'/monitor?task_id=task1&image=0') as r:
                state=json.load(r)
                self.assertEqual(state['task_id'],'task1');self.assertNotIn('rgb',state)
                self.assertNotIn('turn_capture', state)
                self.assertEqual(state['places'][0]['observation_id'], 0)
            with urlopen(base+'/monitor/keyframe?task_id=task1&observation_id=0') as r:
                self.assertEqual(r.headers['Content-Type'], 'image/png')
                self.assertEqual(r.read(), keyframe.read_bytes())
            with self.assertRaises(HTTPError) as missing:
                urlopen(base+'/monitor/keyframe?task_id=wrong&observation_id=0')
            self.assertEqual(missing.exception.code, 404)
            with self.assertRaises(HTTPError) as error:urlopen(base+'/monitor?task_id=wrong')
            self.assertEqual(error.exception.code,409)
        finally:
            server.shutdown();server.server_close();thread.join()
