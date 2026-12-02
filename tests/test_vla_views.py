"""Camera config and HTTP client checks, without model dependencies."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from navgpt.settings import load, SettingsError
from navgpt.planner.runner import mcp_env_for
from navgpt.planner.tools import vla_client
from navgpt.launch import _vla_mismatch
from navgpt.vla import api
from navgpt.vla.views import validate_camera_config

ROOT = Path(__file__).resolve().parents[1]


class VLAViewTests(unittest.TestCase):
    def settings(self, camera):
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / 'experiment.yaml'
            file.write_text('vla:\n  checkpoint: /models/NavGPT3-4B\n' + camera)
            return load(file)

    def test_yaml_single_view_reaches_service_and_both_planner_configs(self):
        settings = self.settings('  view_num: 1\n  camera_weights: [1.0]\n  camera_names: [Front View]\n')
        options = settings.vla_options()
        self.assertEqual(options['view_num'], 1)
        self.assertEqual(options['camera_weights'], [1.0])
        self.assertEqual(options['camera_names'], ['Front View'])
        cfg = settings.run_config()
        self.assertEqual(cfg.vla_view_num, 1)
        self.assertEqual(mcp_env_for(cfg, None)['NAVGPT_VLA_VIEW_NUM'], '1')
        go2 = load(ROOT / 'configs/experiments/go2.example.yaml')
        self.assertEqual(go2.run_config().vla_view_num, 1)
        self.assertEqual(go2.section('vla')['view_num'], 1)

    def test_default_remains_four_views(self):
        cfg = self.settings('').run_config()
        self.assertEqual(cfg.vla_view_num, 4)
        self.assertEqual(vla_client.NavGPTVLAClient('http://unused').views,
                         ('front', 'right', 'back', 'left'))

    def test_invalid_camera_configuration_rejected_at_yaml_load(self):
        for camera in ('  view_num: 0\n', '  view_num: true\n', '  view_num: 1.0\n',
                       '  view_num: 8\n', '  view_num: 1\n  camera_weights: [1, 2]\n',
                       '  view_num: 1\n  camera_names: []\n',
                       '  view_num: 1\n  camera_weights: [.nan]\n',
                       '  view_num: 1\n  camera_weights: [-1]\n'):
            with self.subTest(camera=camera), self.assertRaises(SettingsError):
                self.settings(camera)
        with self.assertRaises(ValueError):
            validate_camera_config(1, camera_names=[''])

    def test_service_startup_receives_single_camera_parameters(self):
        factory = MagicMock()
        module = SimpleNamespace(NavGPTVLA=factory)
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, {'navgpt.vla.agent': module}), \
                patch.object(api, 'create_app') as create, patch.object(api.signal, 'signal'), \
                patch.object(api.atexit, 'register'), patch.object(sys, 'excepthook'), \
                patch.object(api.logging, 'basicConfig'), patch.object(api.logging, 'FileHandler'):
            api.main(dict(model_path='/models/NavGPT3-4B', result_path=directory,
                          view_num=1, camera_names=['Front View'], camera_weights=[1.]))
        self.assertEqual(factory.call_args.kwargs['view_num'], 1)
        self.assertEqual(factory.call_args.kwargs['camera_names'], ['Front View'])
        self.assertEqual(factory.call_args.kwargs['camera_weights'], [1.])
        self.assertEqual(create.call_args.args[1]['view_num'], 1)
        create.return_value.run.assert_called_once()

    def test_single_camera_act_and_history_send_only_front(self):
        client = vla_client.NavGPTVLAClient('http://unused', view_num=1)
        views = dict(front='front-image', right='right-image', back='back-image', left='left-image')
        with patch.object(vla_client.requests, 'post') as post:
            post.return_value.json.return_value = [{}, [[0, 0, 0]] * 8]
            client.act(views, 'forward', 'episode', [0, 0, 0], [1, 0, 0, 0])
            payload = post.call_args.kwargs['json']
            self.assertEqual({k: v for k, v in payload.items() if k.startswith('rgb_')},
                             {'rgb_front': 'front-image'})
            self.assertEqual(payload['view_num'], 1)
            client.observe_history({'front': 'front-image'})
            self.assertEqual(post.call_args.kwargs['json'], {'rgb_front': 'front-image', 'view_num': 1})
            before = post.call_count
            with self.assertRaises(ValueError):
                client.observe_history({'right': 'right-image'})
            self.assertEqual(post.call_count, before)

    def test_four_camera_order_and_wire_format_remain_compatible(self):
        client = vla_client.NavGPTVLAClient('http://unused')
        views = dict(left='L', back='B', right='R', front='F')
        with patch.object(vla_client.requests, 'post') as post:
            post.return_value.json.return_value = [{}, [[0, 0, 0]] * 8]
            client.act(views, 'forward', 'episode', [0, 0, 0], [1, 0, 0, 0])
            payload = post.call_args.kwargs['json']
            self.assertEqual([k for k in payload if k.startswith('rgb_')],
                             ['rgb_front', 'rgb_right', 'rgb_back', 'rgb_left'])
            self.assertNotIn('view_num', payload)
            with self.assertRaises(ValueError):
                client.act({'front': 'F'}, 'forward', 'episode', [0, 0, 0], [1, 0, 0, 0])

    def test_client_info_and_service_reuse_detect_view_mismatch(self):
        client = vla_client.NavGPTVLAClient('http://unused', view_num=1)
        with patch.object(vla_client.requests, 'get') as get:
            get.return_value.json.return_value = {'model_version': 'model', 'view_num': 4}
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                client.info()
            get.return_value.json.return_value['view_num'] = 1
            self.assertEqual(client.info()['view_num'], 1)
        info = {'model_version': 'model', 'view_num': 1}
        self.assertIsNone(_vla_mismatch(info, {'model_path': '/x/model', 'view_num': 1}))
        self.assertIn('view_num', _vla_mismatch(info, {'model_path': '/x/model'}))
        self.assertIsNone(_vla_mismatch({'model_version': 'model'}, {'model_path': '/x/model'}))


if __name__ == '__main__':
    unittest.main()
