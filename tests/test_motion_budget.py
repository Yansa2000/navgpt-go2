"""Exercise real routed-motion code with a synthetic pathfinder; no GPU needed."""
import threading
import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock, patch


@unittest.skipUnless(find_spec("numpy") and find_spec("quaternion"), "requires Environment Python")
class MotionBudgetTests(unittest.TestCase):
    def environment(self, remaining=11, points=None, routed=True):
        import numpy as np
        import quaternion  # noqa: F401; registers numpy.quaternion
        from navgpt.environment.r2r import R2RCEEnv
        agent = SimpleNamespace(position=np.zeros(3, dtype=np.float32), rotation=np.quaternion(1, 0, 0, 0))
        def get_state():
            return SimpleNamespace(position=agent.position.copy(), rotation=agent.rotation)
        def set_state(state):
            agent.position = np.asarray(state.position, dtype=np.float32)
            agent.rotation = state.rotation
        agent.get_state, agent.set_state = get_state, set_state
        env = object.__new__(R2RCEEnv)
        env.config = {"step_size_m": .25, "max_steps": 100}
        env._step_index, env._done, env._stop_called = 100 - remaining, False, False
        env._ep, env._lock, env.blind = {}, threading.RLock(), False
        env._agent_path, env._collisions = [[0., 0., 0.]], 0
        env._sim = SimpleNamespace(get_agent=lambda _: agent, step=Mock())
        env._agent_state = lambda: (agent.position.copy(), agent.rotation)
        env._forward_vector = lambda _: np.array([0., 0., -1.])
        env._record_motion_frame = Mock()
        env._pose_dict = lambda p, r: {"position": p.tolist()}
        def find_path(path):
            path.points = ([path.requested_start] + [np.array(p, dtype=np.float32) for p in points]
                           if points else [path.requested_start, path.requested_end])
            path.geodesic_distance = sum(float(np.linalg.norm(b - a)) for a, b in zip(path.points, path.points[1:]))
            return routed
        env._pathfinder = SimpleNamespace(snap_point=lambda p: p, find_path=find_path)
        return env

    def move(self, env, distance):
        from navgpt.environment.r2r import R2RCEEnv
        with patch.dict("sys.modules", habitat_sim=SimpleNamespace(ShortestPath=SimpleNamespace)):
            return R2RCEEnv.step_hightolow.__wrapped__(env, 0, distance, route=True)

    def test_remaining_eleven_steps_walks_prefix_and_exhausts(self):
        env = self.environment()
        out = self.move(env, 10)
        self.assertEqual(out["walked_m"], 2.75)
        self.assertEqual(out["pose"]["position"], [0., 0., -2.75])
        self.assertEqual(out["steps_used"], 11)
        self.assertEqual(out["step_count"], 100)
        self.assertTrue(out["truncated"] and out["budget_exhausted"] and env._done)
        self.assertEqual(out["end_reason"], "step_budget_exhausted")
        self.assertFalse(out["blocked"])

    def test_exact_budget_fit_is_executed(self):
        env = self.environment()
        out = self.move(env, 2.75)
        self.assertEqual(out["walked_m"], 2.75)
        self.assertEqual(out["steps_used"], 11)
        self.assertTrue(out["truncated"])

    def test_prefix_crosses_corner_and_commits_partial_last_leg(self):
        env = self.environment(remaining=6, points=[[0, 0, -1], [1, 0, -1], [1, 0, -10]])
        out = self.move(env, 10)
        self.assertEqual(out["pose"]["position"], [.5, 0., -1.])
        self.assertEqual(out["walked_m"], 1.5)
        self.assertEqual(out["steps_used"], 6)
        self.assertEqual(env._agent_path[-1], [.5, 0., -1.])
        self.assertFalse(out["blocked"])

    def test_short_route_is_charged_and_reports_actual_steps(self):
        env = self.environment(remaining=20)
        out = self.move(env, .3)
        self.assertAlmostEqual(out["walked_m"], .3)
        self.assertEqual(out["steps_used"], 2)
        self.assertFalse(out["budget_exhausted"])

    def test_obstacle_is_distinct_from_budget_exhaustion(self):
        env = self.environment(remaining=20, routed=False)
        out = self.move(env, 10)
        self.assertTrue(out["blocked"])
        self.assertFalse(out["budget_exhausted"] or out["truncated"])
        self.assertEqual(out["steps_used"], 1)
        self.assertEqual(out["walked_m"], 0)

    def test_empty_budget_never_moves(self):
        env = self.environment(remaining=0)
        out = self.move(env, 10)
        self.assertEqual(out["walked_m"], 0)
        self.assertEqual(out["steps_used"], 0)
        self.assertTrue(out["budget_exhausted"])
        self.assertFalse(out["blocked"])
