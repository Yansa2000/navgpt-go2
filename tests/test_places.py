"""Pure graph and task-memory behavior; no SDK, NumPy or Habitat required."""
import ast
from dataclasses import dataclass
import math
from pathlib import Path
import unittest

import yaml
from navgpt.places import derive_places, place_route
from navgpt.robot.places import Places


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    yaw: float
    received: float
    frame_id: str = 'odom'


def config():
    cfg=yaml.safe_load((Path(__file__).resolve().parents[1]/'configs/experiments/go2.example.yaml').read_text())['robot']
    cfg.update(place_spacing_m=.19,place_snap_frac=.2,max_age_s=1.,odometry_max_speed_mps=10.)
    return cfg


class GraphTests(unittest.TestCase):
    def test_golden_graph_stable_ids_shortest_walk_and_disconnected_jump(self):
        path=[[0,0,0],[.2,0,0],[.2,0,.2],[.2,0,0],[0,0,0]]
        g=derive_places(path,spacing_m=.19,snap_frac=.2)
        self.assertEqual([n['position'] for n in g['nodes']],[[0.,0.,0.],[.2,0.,0.],[.2,0.,.2]])
        self.assertEqual([n['visits'] for n in g['nodes']],[2,2,1])
        self.assertEqual(place_route(g,0,2),([0,1,2],.4))
        self.assertEqual(derive_places(path[:3],spacing_m=.19)['nodes'][2]['path_index'],2)
        jump=derive_places([[0,0,0],[2,0,0]],spacing_m=.19)
        self.assertEqual(place_route(jump,0,1),(None,None))
        self.assertEqual(derive_places(path,max_nodes=1)['nodes'][0]['id'],0)

    def test_simulation_wrappers_preserve_arguments_and_defaults(self):
        source=(Path(__file__).resolve().parents[1]/'navgpt/environment/r2r.py').read_text()
        functions=[n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name in ('_derive_places','_place_route')]
        namespace=dict(derive_places=derive_places,place_route=place_route)
        exec(compile(ast.Module(body=functions,type_ignores=[]),'<simulation wrappers>','exec'),namespace)
        path=[[0,0,0],[.2,0,0],[.4,0,0]]
        self.assertEqual(namespace['_derive_places'](path,.19,.2,.5,64),
                         derive_places(path,.19,.2,.5,64,turn_deg=45,details=True))
        g=derive_places(path,.19,.2)
        self.assertEqual(namespace['_place_route'](g,2,0),([2,1,0],.4))


class PlacesTests(unittest.TestCase):
    def make(self,coordinates):
        memory=Places(config())
        memory.begin()
        for i,(x,y) in enumerate(coordinates):
            memory.append(Pose(x,y,0.,i*.1))
        return memory

    def test_annotate_current_anchor_overwrite_clause_and_selection(self):
        p=self.make([(0,0),(1,0),(2,0)])
        named=p.annotate(p.path[-1],'End','caption',clause='2')
        self.assertEqual(named['recorded_place'],1)
        self.assertEqual(named['anchor'],[2,0])
        self.assertEqual(named['clause'],2)
        updated=p.annotate(p.path[-1],'Renamed',place=[0,0],clause='invalid')
        self.assertEqual(updated['recorded_place'],0)
        self.assertEqual(updated['anchor'],[0,0])
        out=p.annotate(p.path[-1],'Again',place=0)
        self.assertEqual(out['replaced_the_name'],'Renamed')
        self.assertEqual(p.plan(0)['goal'],[0,0])

    def test_resolve_id_name_coordinate_and_invalid_targets(self):
        p=self.make([(0,0),(1,0),(2,0)])
        p.annotate(p.path[-1],'End')
        for pid in (0,1):
            p.annotate(p.path[-1],'Same',place=pid)
        self.assertEqual(p.plan(' same ')['went_to_place'],1)
        self.assertEqual(p.plan('1')['went_to_place'],1)
        self.assertEqual(p.plan([2,0])['went_to_place'],1)
        for target in (True,1.5,[float('nan'),0],[100,100],'absent',99):
            with self.subTest(target=target),self.assertRaises(ValueError):
                p.plan(target)

    def test_sparse_return_prunes_revisited_detour_without_unwalked_chords(self):
        p=self.make([(0,0),(.2,0),(.4,0),(.4,.2),(.4,.4),(.4,.2),(.4,0),(.6,0)])
        plan=p.plan(0)
        self.assertEqual(plan['route'],[0])
        self.assertIn([.4,0],plan['points'])
        self.assertNotIn([.4,.4],plan['points'])
        self.assertAlmostEqual(plan['route_m'],.6)
        self.assertEqual(plan['points'][-1],[0,0])
        for a,b in zip(plan['points'],plan['points'][1:]):
            self.assertLessEqual(math.dist(a,b),.201)
        self.assertEqual(len(p.listing()['places']),1)

    def test_straight_travel_and_in_place_yaw_keep_only_start(self):
        p=self.make([(i*.25,0) for i in range(1201)])
        for _ in range(10):
            previous=p.path[-1]
            p.append(Pose(previous.x,previous.y,previous.yaw+.2,previous.received+.1))
        listing=p.listing()['places']
        self.assertEqual([(n['id'],n['kind']) for n in listing],[(0,'start')])
        self.assertAlmostEqual(listing[0]['route_m'],300)

    def test_matches_simulation_turns_and_keeps_semantic_ids(self):
        coordinates=[(i*.25,0) for i in range(41)]
        coordinates += [(10,i*.25) for i in range(1,41)]
        p=self.make(coordinates)
        simulated=derive_places([[x,0,y] for x,y in coordinates],spacing_m=.19,
                                snap_frac=.2,max_nodes=0,turn_deg=45,details=True)
        graph=p.graph(p.path)
        self.assertEqual([n['kind'] for n in graph['nodes']],['start','turn'])
        self.assertEqual([n['path_index'] for n in graph['nodes']],
                         [n['path_index'] for n in simulated['nodes']])
        prefix=[(n['id'],n['position']) for n in graph['nodes']]
        landmark=p.annotate(p.path[-1],'Doorway')
        self.assertEqual(landmark['recorded_place'],2)
        p.append(Pose(10,10.25,0,p.path[-1].received+.1))
        self.assertEqual(p.annotate(p.path[-1],'Same doorway')['recorded_place'],2)
        self.assertEqual([(n['id'],n['position']) for n in p.graph(p.path)['nodes'][:2]],prefix)
        plan=p.plan(0)
        self.assertIn([10,0],plan['points'])
        self.assertAlmostEqual(plan['route_m'],20.25)
        for a,b in zip(plan['points'],plan['points'][1:]):
            self.assertLessEqual(math.dist(a,b),.251)

    def test_semantic_nodes_have_no_default_sixty_four_limit(self):
        p=self.make([(0,0)])
        for i in range(1,71):
            pose=Pose(i,0,0,i*.1)
            p.append(pose)
            self.assertEqual(p.annotate(pose,'Door '+str(i))['recorded_place'],i)
        self.assertEqual(len(p.listing()['places']),71)
        self.assertEqual(p.associate(dict(x=100,y=0,frame_id='odom'),99),None)

    def test_positive_node_cap_refuses_semantic_creation_without_overwriting(self):
        p=self.make([(0,0),(1,0)])
        p.cfg['place_max_nodes']=1
        with self.assertRaisesRegex(ValueError,'node limit'):
            p.annotate(p.path[-1],'Door')
        self.assertEqual(p.labels,{})
        self.assertEqual(p.semantic_indices,[])

    def test_frame_gap_and_same_frame_invalidity_are_sticky(self):
        for sample in (Pose(.5,0,0,.3,'new'),Pose(.5,0,0,5.),Pose(50.,0,0,.3)):
            p=self.make([(0,0),(.2,0)])
            p.append(sample)
            with self.assertRaises(RuntimeError): p.plan(0)
            self.assertTrue(p.listing()['places'])
            self.assertFalse(p.listing()['navigation_valid'])
        p=self.make([(0,0),(.2,0)])
        p.invalidate('manual takeover')
        p.append(Pose(.4,0,0,.2))
        self.assertEqual(len(p.path),2)
        self.assertIsNone(p.associate({'x':.2,'y':0,'frame_id':'odom'},7))
        self.assertEqual(p.frames,{})
        with self.assertRaises(RuntimeError): p.plan(0)

    def test_keyframes_reference_executed_samples_and_replace_previous_call(self):
        p=self.make([(0,0),(.2,0),(.4,0)])
        frames=p.finish_vla(0)
        self.assertTrue(frames)
        self.assertEqual(p.plan('wp 2')['goal'],[.2,0])
        with self.assertRaises(ValueError): p.plan('wp 999')
        self.assertEqual(p.finish_vla(2),[])
        with self.assertRaises(ValueError): p.plan('wp 1')
