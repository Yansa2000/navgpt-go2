"""Sparse simulation places: critical poses, stable IDs and walked returns."""
import ast
import json
import math
from pathlib import Path
import threading
import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

from navgpt.places import derive_places, place_route


def simulation_helpers():
    tree = ast.parse((Path(__file__).resolve().parents[1] / 'navgpt/environment/r2r.py').read_text())
    wrappers = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                and n.name in ('_derive_places', '_place_route')]
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'R2RCEEnv')
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef)
               and n.name in ('_graph', 'create_place')]
    for method in methods:
        method.decorator_list = []
    ns = dict(math=math, derive_places=derive_places, place_route=place_route)
    exec(compile(ast.Module(body=wrappers + methods, type_ignores=[]), '<places>', 'exec'), ns)
    return ns


def line(start, end, steps):
    return [[start[j] + (end[j]-start[j])*i/steps for j in range(3)] for i in range(steps+1)]


class KeyPlacesTests(unittest.TestCase):
    def setUp(self):
        self.helpers = simulation_helpers()
        self.graph = self.helpers['_derive_places']

    def test_long_straight_noise_and_stationary_turns_keep_only_start(self):
        path = line([0, 0, 0], [300, 0, 0], 1200)
        for i, p in enumerate(path):
            p[2] = .02 * math.sin(i)
        path += [path[-1][:] for _ in range(100)]
        self.assertEqual(len(self.graph(path)['nodes']), 1)

    def test_turn_and_semantic_landmark_are_retained_with_stable_ids(self):
        path = line([0, 0, 0], [10, 0, 0], 40)
        path += line([10, 0, 0], [10, 0, 10], 40)[1:]
        prefix = self.graph(path)
        self.assertEqual([n['kind'] for n in prefix['nodes']], ['start', 'turn'])
        self.assertLessEqual(math.dist(prefix['nodes'][1]['position'], [10, 0, 0]), 1.25)
        marked = self.graph(path, semantic_indices=[80])
        self.assertEqual(marked['nodes'][:2], prefix['nodes'])
        self.assertEqual(marked['nodes'][-1]['kind'], 'semantic')
        longer = path + line([10, 0, 10], [10, 0, 20], 40)[1:]
        self.assertEqual(self.graph(longer, semantic_indices=[80])['nodes'], marked['nodes'])

    def test_semantic_nodes_continue_after_sixty_four_and_teleports_are_not_turns(self):
        path = line([0, 0, 0], [350, 0, 0], 1400)
        graph = self.graph(path, semantic_indices=range(20, 1401, 20))
        self.assertEqual(len(graph['nodes']), 71)
        self.assertEqual(graph['nodes'][-1]['position'], path[-1])
        jump = self.graph([[0, 0, 0], [100, 0, 0]], semantic_indices=[1])
        self.assertEqual(place_route(jump, 0, 1), (None, None))
        self.assertEqual(len(self.graph([[0, 0, 0], [100, 0, 0]])['nodes']), 1)

    def test_current_route_includes_long_uncommitted_tail_and_refuses_jump(self):
        path = line([0, 0, 0], [10, 0, 0], 40)
        graph = self.graph(path)
        self.assertEqual(self.helpers['_place_route'](graph, graph['current'], 0), ([0], 10.0))
        graph = self.graph(path + [[100, 0, 100]])
        self.assertEqual(self.helpers['_place_route'](graph, graph['current'], 0), (None, None))

    def test_explicit_semantic_creation_reuses_nearby_and_keeps_previous_ids(self):
        env = SimpleNamespace(_ep={}, _done=False, _lock=threading.RLock(),
                              _agent_path=line([0, 0, 0], [10, 0, 0], 40),
                              _semantic_places=[], config=dict(place_spacing_m=2.5,
                              place_snap_frac=.6, place_jump_m=.5, place_max_nodes=0))
        env._graph = self.helpers['_graph'].__get__(env)
        create = self.helpers['create_place'].__get__(env)
        self.assertEqual(create(), {'place': 1})
        self.assertEqual(create(), {'place': 1})
        env._agent_path += line([10, 0, 0], [10.5, 0, 0], 2)[1:]
        self.assertEqual(create(), {'place': 1})
        env._agent_path += line([10.5, 0, 0], [20, 0, 0], 38)[1:]
        self.assertEqual(create(), {'place': 2})
        self.assertEqual(env._graph()['nodes'][1]['position'], [10., 0., 0.])


@unittest.skipUnless(find_spec('numpy') and find_spec('quaternion'), 'requires Environment Python')
class SparseReturnTests(unittest.TestCase):
    def test_return_replays_corner_and_long_tail_instead_of_chord(self):
        import numpy as np
        import quaternion  # noqa: F401
        from navgpt.environment.r2r import DEFAULTS, R2RCEEnv
        env = object.__new__(R2RCEEnv)
        env.config = dict(DEFAULTS)
        env._ep, env._done, env._stop_called = {}, False, False
        env._lock, env.blind = threading.RLock(), True
        path = line([0, 0, 0], [10, 0, 0], 40) + line([10, 0, 0], [10, 0, 10], 40)[1:]
        env._agent_path, env._semantic_places = path[:], []
        env._step_index = 0
        env._pos, env._rot = np.array(path[-1]), np.quaternion(1, 0, 0, 0)
        env._agent_state = lambda: (env._pos, env._rot)
        env._pose_dict = lambda p, r: {'position': p.tolist()}
        result = R2RCEEnv.retrace_to.__wrapped__(env, place=0)
        self.assertTrue(result['arrived'])
        self.assertAlmostEqual(result['retraced_m'], 20.)
        self.assertAlmostEqual(result['route_m'], 20.)
        self.assertIn([10., 0., 0.], env._agent_path[len(path):])
        self.assertEqual(env._agent_path[-1], [0., 0., 0.])


@unittest.skipUnless(find_spec('mcp'), 'requires Planner Python')
class LandmarkToolTests(unittest.TestCase):
    def test_annotate_without_id_creates_node_before_fetching_labels(self):
        from navgpt.planner.tools import mcp_tools as tools
        payload = {'places': [dict(id=1, xy=[10, 0], straight_m=0)]}
        def call(verb, inputs):
            return {'place': 1} if verb.endswith('create_place') else {'position': [10, 0, 0]}
        with patch.object(tools, '_call', side_effect=call) as calls, \
             patch.object(tools, '_fetch_places', return_value=payload), \
             patch.object(tools, '_place_labels', {}), \
             patch.object(tools, '_dump_labels'), patch.object(tools, '_live_log'), \
             patch.object(tools, '_format_places', return_value='places'):
            result = json.loads(tools.add_place('Doorway', 'Observed door')[0])
            self.assertEqual(result['recorded_place'], 1)
            self.assertTrue(calls.call_args_list[0].args[0].endswith('create_place'))
            calls.reset_mock()
            tools.add_place('Renamed doorway', place=1)
            self.assertFalse(any(c.args[0].endswith('create_place') for c in calls.call_args_list))
