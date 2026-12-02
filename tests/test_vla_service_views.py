"""VLA service tests use decoded images and fake inference; no weights or GPU."""
import base64
import hashlib
from io import BytesIO
import unittest

try:
    import numpy as np
    import flask
    import quaternion
except ImportError:
    raise unittest.SkipTest('VLA service checks require the VLA environment')
from PIL import Image
from navgpt.vla.api import NavGPTVLAService, create_app


def encoded(value):
    buffer = BytesIO()
    Image.new('RGB', (4, 4), (value, value, value)).save(buffer, format='PNG')
    return base64.b64encode(buffer.getvalue()).decode()


class FakeAgent:
    def __init__(self, views):
        self.view_num = views
        self.camera_weights = [1.] if views == 1 else [2., 1., .5, 1.]
        self.camera_names = ['Front View'] if views == 1 else ['Front View', 'Right View', 'Back View', 'Left View']
        self.audit_history = False
        self.history_digest = hashlib.sha256()
        self.rgb_lists = [[] for _ in range(views)]
        self.multi_res_cache = {}
        self.calls = []

    def observe_history(self, images):
        assert len(images) == self.view_num
        for history, image in zip(self.rgb_lists, images):
            history.append(image)

    def act(self, images, text):
        self.calls.append(([int(image[0, 0, 0]) for image in images], text))
        self.observe_history(images)
        if text == 'accept-stop':
            return [[0.,0.,0.] for _ in range(8)]
        side = 1 if text == 'accept-left' else -1 if text == 'accept-right' else 0
        return [[float(i) / 8, side*float(i)/10, side*float(i)/10] for i in range(8)]

    def reset(self):
        self.rgb_lists = [[] for _ in range(self.view_num)]


class VLAServiceViewTests(unittest.TestCase):
    def test_cancel_clears_waiting_predictions_before_active_inference_finishes(self):
        import threading
        import time
        agent = FakeAgent(1)
        entered, release = threading.Event(), threading.Event()
        original = agent.act
        def act(images, text):
            entered.set()
            release.wait(2)
            return original(images, text)
        agent.act = act
        app = create_app(NavGPTVLAService(agent), {'view_num': 1, 'model_path': '/test/model'})
        with app.test_client() as client:
            self.assertEqual(client.post('/reset', json={'task_id': 'task'}).status_code, 200)
        responses = {}
        def predict(identity):
            with app.test_client() as client:
                payload = dict(rgb_front=encoded(10), text='forward', task_id='task',
                               request_id=identity, reference={}, request_budget_s=2.)
                responses[identity] = client.post('/predict', json=payload).status_code
        active = threading.Thread(target=predict, args=('active',))
        queued = threading.Thread(target=predict, args=('queued',))
        active.start()
        self.assertTrue(entered.wait(1))
        queued.start()
        time.sleep(.02)
        try:
            with app.test_client() as client:
                reply = client.post('/cancel', json={'task_id': 'task', 'request_ids': ['active', 'queued']})
                self.assertEqual(reply.status_code, 200)
            queued.join(.5)
            self.assertFalse(queued.is_alive())
            self.assertEqual(responses['queued'], 409)
            self.assertTrue(active.is_alive())
        finally:
            release.set()
            active.join(1)
            queued.join(1)
        self.assertEqual(responses['active'], 409)
        self.assertEqual(len(agent.calls), 1)
        with app.test_client() as client:
            self.assertEqual(client.post('/reset', json={'task_id': 'task'}).status_code, 200)
        self.assertEqual(agent.rgb_lists, [[]])

    def setup_service(self, views=1):
        agent = FakeAgent(views)
        app = create_app(NavGPTVLAService(agent), {'view_num': views, 'model_path': '/test/model'})
        return agent, app.test_client()

    def payload(self, views=1):
        out = dict(rgb_front=encoded(10), text='forward', global_gps=[0, 0, 0],
                   global_compass=[1, 0, 0, 0], is_stuck=False)
        if views == 4:
            out.update(rgb_right=encoded(20), rgb_back=encoded(30), rgb_left=encoded(40))
        return out

    def test_single_front_act_observe_reset_and_info(self):
        agent, client = self.setup_service()
        info = client.get('/info').get_json()
        self.assertEqual(info['view_num'], 1)
        self.assertEqual(info['view_names'], ['front'])
        response = client.post('/act', json=self.payload())
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        action, navigation = response.get_json()
        self.assertEqual(action['action'], 'TELEPORT')
        self.assertEqual(len(navigation), 8)
        self.assertEqual(agent.calls, [([10], 'forward')])
        response = client.post('/observe', json={'rgb_front': encoded(50), 'view_num': 1})
        self.assertEqual(response.status_code, 200)
        self.assertEqual([len(h) for h in agent.rgb_lists], [2])
        self.assertEqual(client.post('/reset', json={}).status_code, 200)
        self.assertEqual([len(h) for h in agent.rgb_lists], [0])

    def test_legacy_four_view_act_and_history_keep_model_order(self):
        agent, client = self.setup_service(4)
        response = client.post('/act', json=self.payload(4))
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        self.assertEqual(agent.calls, [([10, 20, 30, 40], 'forward')])
        payload = {key: val for key, val in self.payload(4).items() if key.startswith('rgb_')}
        self.assertEqual(client.post('/observe', json=payload).status_code, 200)
        self.assertEqual([len(h) for h in agent.rgb_lists], [2, 2, 2, 2])
        self.assertEqual(client.get('/info').get_json()['view_names'], ['front', 'right', 'back', 'left'])

    def test_bad_images_and_view_mismatch_never_mutate_history(self):
        for views in (1, 4):
            agent, client = self.setup_service(views)
            bad = [dict(self.payload(views), view_num=4 if views == 1 else 1),
                   dict(self.payload(views), rgb_front='not-a-png'),
                   {k: v for k, v in self.payload(views).items() if k != 'rgb_front'},
                   dict(self.payload(views), rgb_unknown=encoded(50))]
            if views == 1:
                bad.append(self.payload(4))
            for payload in bad:
                for endpoint in ('/act', '/observe'):
                    with self.subTest(views=views, endpoint=endpoint, keys=list(payload)):
                        response = client.post(endpoint, json=payload)
                        self.assertEqual(response.status_code, 400, response.get_data(as_text=True))
                        self.assertIn('error', response.get_json())
            self.assertFalse(agent.calls)
            self.assertTrue(all(len(h) == 0 for h in agent.rgb_lists))

    def test_raw_robot_prediction_has_no_habitat_pose_or_teleport(self):
        agent, client = self.setup_service()
        info = client.get('/info').get_json()
        self.assertTrue(info['raw_waypoint_prediction'])
        self.assertEqual(client.post('/reset',json={'task_id':'robot-task'}).status_code,200)
        payload = dict(rgb_front=encoded(10),view_num=1,text='forward',task_id='robot-task',
                       request_id='prediction-1',reference={'pose':{'x':1.,'y':2.,'yaw':.3}})
        reply = client.post('/predict',json=payload)
        self.assertEqual(reply.status_code,200,reply.get_data(as_text=True))
        data = reply.get_json()
        self.assertNotIn('action',data)
        self.assertEqual(data['reference'],payload['reference'])
        self.assertEqual(data['request_id'],'prediction-1')
        self.assertEqual(data['waypoint_frame'],'camera_forward_left')
        self.assertGreaterEqual(data['inference_duration_s'], 0)
        self.assertIsNone(data['model_duration_s'])  # FakeAgent has no model execution timer.
        self.assertEqual(len(agent.rgb_lists[0]),1)
        self.assertEqual(client.post('/act',json=self.payload()).status_code,409)
        self.assertEqual(client.post('/observe',json={'rgb_front':encoded(20)}).status_code,409)
        client.post('/reset',json={'task_id':'other-task'})
        self.assertEqual(client.post('/predict',json=payload).status_code,409)
        self.assertEqual(len(agent.rgb_lists[0]),0)

    def test_bad_pose_or_json_does_not_add_a_front_frame(self):
        agent, client = self.setup_service()
        for payload in ([], dict(self.payload(), global_compass=[0, 0, 0, 0]),
                        dict(self.payload(), global_gps=[1]), dict(self.payload(), text=None)):
            response = client.post('/act', json=payload)
            self.assertEqual(response.status_code, 400)
        self.assertFalse(agent.calls)
        self.assertEqual(len(agent.rgb_lists[0]), 0)


if __name__ == '__main__':
    unittest.main()


class VLAServiceAcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.agent = FakeAgent(1)
        self.app = create_app(NavGPTVLAService(self.agent),
                              {'view_num':1,'model_path':'/test/model','require_acceptance':True},
                              checkpoint_validation={'format':'fake-test-only'})
        self.client = self.app.test_client()

    def test_unaccepted_service_refuses_prediction_and_real_case_gate_clears_history(self):
        from tests.go2_vla_fixtures import cases
        self.client.post('/reset',json={'task_id':'task'})
        payload = dict(rgb_front=encoded(10),view_num=1,text='forward',request_id='req',task_id='task',reference={})
        self.assertEqual(self.client.post('/predict',json=payload).status_code,409)
        self.assertFalse(self.agent.calls)
        self.assertEqual(self.client.post('/acceptance',json={}).status_code,409)
        self.client.post('/reset',json={})
        reply = self.client.post('/acceptance',json=dict(cases=cases(encoded),waypoint_scale=[1.,1.,1.]))
        self.assertEqual(reply.status_code,200)
        self.assertTrue(reply.get_json()['passed'],reply.get_json())
        self.assertEqual(self.agent.rgb_lists,[[]])
        info = self.client.get('/info').get_json()
        self.assertEqual(info['acceptance']['instance_id'],info['instance_id'])
        self.client.post('/reset',json={'task_id':'task'})
        self.assertEqual(self.client.post('/predict',json=payload).status_code,200)

    def test_failed_revalidation_revokes_previous_acceptance(self):
        from tests.go2_vla_fixtures import cases
        good = dict(cases=cases(encoded),waypoint_scale=[1.,1.,1.])
        self.assertTrue(self.client.post('/acceptance',json=good).get_json()['passed'])
        self.assertEqual(self.client.post('/acceptance',json={}).status_code,400)
        self.assertIsNone(self.client.get('/info').get_json()['acceptance'])
