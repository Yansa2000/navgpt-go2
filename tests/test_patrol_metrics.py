import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec('numpy'), 'Uses the Environment Python')
class PatrolMetricsTests(unittest.TestCase):
    def env(self, path):
        from navgpt.environment.r2r import R2RCEEnv
        from navgpt.environment.task_scoring import distance
        env = R2RCEEnv.__new__(R2RCEEnv)
        loop = [[0, 0, 0], [10, 0, 0], [10, 0, 10], [0, 0, 10], [0, 0, 0]]
        env._ep = {'episode_id': 'loop', 'start_position': loop[0], 'goals': [{'position': loop[0]}],
                   'task': {'type': 'patrol', 'checkpoints': loop[1:-1], 'order': 'either',
                            'checkpoint_radius_m': 1, 'min_path_length_m': 32, 'reference_length_m': 40}}
        env._gt = {'loop': loop}
        env._agent_path = path
        env._stop_called = True
        env._geodesic = distance
        env.config = {'success_distance': 1}
        env._step_index = len(path)
        env._collisions = env._teleports = env._teleport_fallbacks = 0
        return env

    def test_stationary_stop_fails_despite_endpoint_success(self):
        result = self.env([[0, 0, 0]])._metrics()
        self.assertEqual(result['endpoint_success'], 1)
        self.assertEqual(result['success'], 0)
        self.assertEqual(result['oracle_success'], 0)

    def test_full_circuit_both_directions_scores(self):
        path = [[0, 0, 0], [10, 0, 0], [10, 0, 10], [0, 0, 10], [0, 0, 0]]
        for p in (path, list(reversed(path))):
            result = self.env(p)._metrics()
            self.assertEqual(result['success'], 1)
            self.assertEqual(result['spl'], 1)
            self.assertEqual(result['oracle_success'], 1)
            self.assertEqual(result['ndtw'], 1)

    def test_missing_checkpoint_return_fails(self):
        result = self.env([[0, 0, 0], [10, 0, 0], [0, 0, 0]])._metrics()
        self.assertEqual(result['success'], 0)

    def test_patrol_can_score_without_dense_gt(self):
        path = [[0, 0, 0], [10, 0, 0], [10, 0, 10], [0, 0, 10], [0, 0, 0]]
        env = self.env(path)
        env._gt = {}
        result = env._metrics()
        self.assertEqual(result['success'], 1)
        self.assertEqual(result['route_completion'], 1)
        self.assertIsNone(result['ndtw'])
        self.assertIsNone(result['sdtw'])


if __name__ == '__main__': unittest.main()
