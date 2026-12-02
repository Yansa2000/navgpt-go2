"""Model acceptance metadata and scenario behavior, without model weights."""
import base64
import unittest

from navgpt.vla.acceptance import check_info, run_cases
from tests.go2_vla_fixtures import accepted_info, cases


class AcceptanceTests(unittest.TestCase):
    def test_requires_exact_checkpoint_current_instance_and_calibrated_scale(self):
        options = {'model_path':'/test/model'}
        check_info(accepted_info(),options,[1.,1.,1.])
        for mutation in ('path','instance','scale','missing','smoke','views'):
            info = accepted_info()
            if mutation == 'path': info['model_path'] = '/other/model'
            if mutation == 'instance': info['instance_id'] = 'new-instance'
            if mutation == 'scale': info['acceptance']['waypoint_scale'] = [2.,1.,1.]
            if mutation == 'missing': info['acceptance'] = None
            if mutation == 'smoke': info['acceptance']['scope'] = 'smoke_or_failed'
            if mutation == 'views': info['view_names'] = ['front','back']
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                check_info(info,options,[1.,1.,1.])

    def test_optional_acceptance_keeps_model_checks_and_requires_matching_server(self):
        options = {'model_path': '/test/model', 'require_acceptance': False}
        info = accepted_info()
        info.update(acceptance=None, acceptance_required=False)
        check_info(info, options, [1., 1., 1.])
        info['model_path'] = '/wrong/model'
        with self.assertRaisesRegex(ValueError, 'model_path'):
            check_info(info, options, [1., 1., 1.])
        info['model_path'] = '/test/model'
        info['acceptance_required'] = True
        with self.assertRaisesRegex(ValueError, 'restart'):
            check_info(info, options, [1., 1., 1.])

    def agent(self):
        class Agent:
            def reset(self): self.rgb_lists = [[]]
            def act(self,images,text):
                self.rgb_lists[0].append(images[0])
                if text == 'accept-stop': return [[0.,0.,0.] for _ in range(8)]
                sign = 1 if text == 'accept-left' else -1 if text == 'accept-right' else 0
                return [[i*.125,sign*i*.1,sign*i*.1] for i in range(8)]
        agent = Agent()
        agent.reset()
        return agent

    def run_scenarios(self, scenarios, agent=None):
        return run_cases(agent or self.agent(),scenarios,[1.,1.,1.],lambda step:[step['rgb_front']])

    def scenarios(self):
        return cases(lambda value:base64.b64encode(bytes([value])).decode())

    def test_direction_scale_history_and_reset_checks(self):
        agent = self.agent()
        report = self.run_scenarios(self.scenarios(),agent)
        self.assertTrue(report['passed'],report)
        self.assertEqual(agent.rgb_lists,[[]])
        self.assertTrue(all([p['history_frames'] for p in c['predictions']] == [1,2] for c in report['cases']))

    def test_smoke_alone_cannot_qualify_for_navigation(self):
        scenarios = self.scenarios()[:1]
        scenarios[0]['behavior'] = 'smoke'
        report = self.run_scenarios(scenarios)
        self.assertTrue(report['cases'][0]['passed'])
        self.assertFalse(report['passed'])

    def test_wrong_direction_interval_nan_or_history_never_qualifies(self):
        for failure in ('direction','interval','nan','history'):
            scenarios = self.scenarios()
            agent = self.agent()
            if failure == 'direction': scenarios[1]['steps'][-1]['instruction'] = 'accept-right'
            if failure == 'interval': scenarios[0]['expected']['x_m'] = [10.,11.]
            if failure == 'nan':
                agent.act = lambda *_:[[float('nan'),0.,0.]]*8
            if failure == 'history':
                agent.act = lambda *_:[[i*.125,0.,0.] for i in range(8)]
            report = self.run_scenarios(scenarios,agent)
            with self.subTest(failure=failure):
                self.assertFalse(report['passed'])
                self.assertTrue(any('error' in c for c in report['cases']))
