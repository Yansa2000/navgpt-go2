"""Place tools against an independently publishing, accelerated measured plant."""
import math
import threading
import time
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest('Go2 place execution requires the robot environment')
from dataclasses import replace
from tests.test_go2_robot import config, motion_record
from tests.test_go2_feedback_bridge import FeedbackSDK
from navgpt.robot.api import Robot
from navgpt.robot.go2 import Controller
from navgpt.robot.places import Places, prune_route_loops
from navgpt.robot.sensors import Pose, Sensors


class PlacesGapTests(unittest.TestCase):
    def test_return_prunes_a_long_loop_at_a_nearby_recorded_revisit(self):
        points = [[0., 0.], [1., 0.], [1., 2.], [0., 2.], [.07, .02], [-1., 0.]]
        self.assertEqual(prune_route_loops(points, .12, 2.5),
                         [points[0], points[-2], points[-1]])
        points[-2] = [.15, 0.]
        self.assertEqual(prune_route_loops(points, .12, 2.5), points)

    def test_ssh_pose_gap_keeps_places_and_rejects_unobserved_route(self):
        cfg = config()
        cfg.update(transport='ssh', max_age_s=.3)
        places = Places(cfg)
        places.begin(Pose(0, 0, 0, 1., 'odom', source='sdk'))
        places.append(Pose(.01, 0, 0, 2., 'odom', source='sdk'))
        self.assertEqual(places.plan(0)['went_to_place'], 0)

        places.append(Pose(.5, 0, 0, 3., 'odom', source='sdk'))
        places.require_valid()
        self.assertIsNone(places.listing()['places'][0]['route'])
        with self.assertRaisesRegex(ValueError, 'odometry gap'):
            places.plan(0)


class PlaceToolsTests(unittest.TestCase):
    def setUp(self):
        self.cfg=config()
        self.cfg.update(period_s=.002,stop_hold_s=.005,stop_timeout_s=.2,max_age_s=.5,
                        frame_timeout_s=.3,position_tolerance_m=.012,yaw_tolerance_rad=.03,
                        max_velocity_mps=1.,max_yaw_rps=4.,rotation_clearance_confirmed=True,
                        odometry_max_speed_mps=20.,odometry_max_yaw_rps=50.,
                        action_timeout_s=12.,heartbeat_timeout_s=60.,place_spacing_m=.08,place_snap_frac=.4)
        self.sensors=Sensors(self.cfg)
        self.sdk=FeedbackSDK(self.sensors,speed_factor=8.)
        self.addCleanup(self.sdk.close)
        self.c=Controller(self.sdk,self.sensors,self.cfg)
        self.robot=Robot(self.c,self.sensors)
        self.addCleanup(self.robot.close)
        self.robot.call('go2__begin_task',{'task_id':'task'})
        deadline=time.monotonic()+1
        while self.sensors.pose is None and time.monotonic()<deadline:
            time.sleep(.002)
        self.assertIsNotNone(self.sensors.pose)

    def call(self,tool,**inputs):
        return self.robot.call('go2__'+tool,dict(task_id='task',**inputs))

    def move(self,turn,distance):
        out=self.call('navigate_relative',turn_deg=turn,distance_m=distance)
        self.assertEqual(out['status'],'succeeded',out)
        return out

    def test_current_anchor_is_distinct_from_graph_node_and_recall_is_read_only(self):
        original=self.call('observe_forward')
        with patch.object(self.sdk,'stop',wraps=self.sdk.stop) as stop:
            labeled=self.call('annotate_node',name='Origin',caption='door',clause=2)
            stop.assert_not_called()
        self.assertEqual(labeled['recorded_place'],0)
        self.assertEqual(labeled['clause'],2)
        self.move(0,.05)  # Still inside node spacing: naming must preserve the actual new pose.
        named=self.call('annotate_node',name='New anchor',place=0)
        self.assertEqual(named['replaced_the_name'],'Origin')
        self.assertEqual(named['anchor'], [0., 0.])
        self.assertEqual(named['at_xy'],[0.,0.])
        with patch.object(self.sensors,'fresh',side_effect=AssertionError('recall is read-only')):
            recalled=self.call('observe_node',place=0)
            listing=self.call('observe_node')
        self.assertTrue(recalled['historical'])
        self.assertIn('rgb',recalled)
        self.assertEqual(listing['places'][0]['name'],'New anchor')
        self.assertNotIn('rgb',listing)
        self.move(0,.14)
        out=self.call('navigate_to_node',target='New anchor')
        self.assertEqual(out['status'],'succeeded',out)
        self.assertTrue(out['arrived'])
        self.assertTrue(out['stop_confirmed'])
        self.assertAlmostEqual(self.sensors.pose.x,named['anchor'][0],delta=.013)
        self.assertFalse(self.c.ended)

    def test_l_shape_returns_along_bend_and_coordinates_select_existing_place(self):
        self.call('annotate_node',name='Start')
        self.move(0,.8)
        corner=(self.sensors.pose.x,self.sensors.pose.y)
        self.move(90,.8)
        end=self.call('annotate_node',name='End')
        original=list(self.robot.places.path)
        back=self.call('navigate_to_node',target=[0.,0.])
        self.assertEqual(back['status'],'succeeded',back)
        self.assertTrue(back['arrived'])
        self.assertLess(math.hypot(self.sensors.pose.x,self.sensors.pose.y),.013)
        # The return must first descend along the vertical arm before crossing the horizontal arm.
        moving=[p for p in motion_record(self.robot)['trajectory'] if p['y']>.05]
        self.assertTrue(moving)
        self.assertTrue(all(abs(p['x']-corner[0])<.04 for p in moving))
        self.assertGreater(back['retraced_m'],.26)
        again=self.call('navigate_to_node',target=end['recorded_place'])
        self.assertEqual(again['status'],'succeeded',again)
        self.assertAlmostEqual(self.sensors.pose.y,end['anchor'][1],delta=.014)
        self.assertTrue(len(self.robot.places.path)>len(original))

    def test_return_merges_curved_odometry_samples_within_short_segment(self):
        points = [(0., 0.), (.12, .025), (.25, .04), (.38, .025), (.50, 0.)]
        with patch.object(self.c, 'segment', wraps=self.c.segment) as segment:
            out = self.c.follow_path(lambda: dict(points=points, goal=points[-1]))
        self.assertTrue(out['arrived'], out)
        self.assertEqual(segment.call_count, 1)
        self.assertEqual(segment.call_args.kwargs['path_points'], points)

    def test_reverse_requires_covered_route_and_rejects_turns(self):
        before = len(self.sdk.moves)
        self.assertEqual(self.call('navigate_relative', turn_deg=0, distance_m=-.2)['status'], 'blocked')
        self.assertEqual(len(self.sdk.moves), before)
        self.move(0, .65)
        out = self.call('navigate_relative', turn_deg=0, distance_m=-.35)
        self.assertEqual(out['status'], 'succeeded', out.get('reason'))
        self.assertAlmostEqual(out['actual_forward_m'], -.35, delta=.05)
        self.assertTrue(all(-.30 <= move['vx'] < 0 and move['vyaw'] == 0 for move in motion_record(self.robot)['moves']))
        self.move(90, 0)
        before = len(self.sdk.moves)
        self.assertEqual(self.call('navigate_relative', turn_deg=0, distance_m=-.2)['status'], 'blocked')
        self.assertEqual(len(self.sdk.moves), before)

    def test_unknown_targets_and_busy_annotation_send_no_motion(self):
        before=len(self.sdk.moves)
        with patch.object(self.sdk,'stop',wraps=self.sdk.stop) as stop:
            bad=self.call('navigate_to_node',target=999)
            self.assertEqual(bad['status'],'failed')
            self.assertIn('unknown place',bad['reason'])
            stop.assert_not_called()
            with self.c.lease:
                self.assertEqual(self.call('annotate_node',name='blocked')['status'],'busy')
        self.assertEqual(before,len(self.sdk.moves))
        with self.assertRaises(ValueError): self.call('annotate_node',name='   ')

    def test_return_route_ignores_geometric_obstacle_depth(self):
        self.call('annotate_node',name='Start')
        self.move(0,.15)
        with self.sensors.lock:
            self.sensors.frame=replace(self.sensors.frame,depth=np.full((12,16),.4))
        count=len(self.robot.places.path)
        out=self.call('navigate_to_node',target=0)
        self.assertEqual(out['status'],'succeeded',out)
        self.assertTrue(out['arrived'])
        self.assertTrue(out['stop_confirmed'])
        self.assertGreaterEqual(len(self.robot.places.path),count)
        self.assertLess(abs(self.sensors.pose.x), self.cfg['position_tolerance_m'])

    def test_start_tolerance_accepts_a_stopped_pose_without_extra_motion(self):
        self.cfg.update(start_arrival_tolerance_m=.5, confirm_motion_stop=False)
        self.call('annotate_node', name='Start')
        self.move(0, .36)
        before = len(self.sdk.moves)
        out = self.call('navigate_to_node', target='Start')
        self.assertTrue(out['arrived'], out)
        self.assertTrue(out['stop_confirmed'])
        self.assertGreater(out['position_error_m'], self.cfg['position_tolerance_m'])
        self.assertLessEqual(out['position_error_m'], .5)
        self.assertEqual(out['arrival_tolerance_m'], .5)
        self.assertEqual(len(self.sdk.moves), before)
        observed = self.call('observe_forward', confirm_stop=True)
        self.assertTrue(observed['at_start'])
        self.assertEqual(observed['start_arrival_tolerance_m'], .5)

    def test_cancel_interrupts_return_and_never_resumes(self):
        self.call('annotate_node',name='Start')
        self.move(0,.18)
        entered=threading.Event()
        original=self.c.segment
        def segment(*args,**kwargs):
            entered.set()
            return original(*args,**kwargs)
        result=[]
        with patch.object(self.c,'segment',side_effect=segment):
            worker=threading.Thread(target=lambda:result.append(self.call('navigate_to_node',target=0)))
            worker.start()
            self.assertTrue(entered.wait(timeout=1))
            self.call('cancel_motion')
            worker.join(timeout=1)
        self.assertFalse(worker.is_alive())
        self.assertEqual(result[0]['status'],'cancelled',result)
        self.assertFalse(self.call('observe_node')['navigation_valid'])
        self.assertFalse(result[0]['arrived'])
        before=len(self.sdk.moves)
        self.call('navigate_to_node',target=0)
        self.assertEqual(len(self.sdk.moves),before)

    def test_vla_executes_and_returns_to_real_keyframe_then_replaces_it(self):
        from navgpt.robot.vla import VLABridge
        from tests.go2_vla_fixtures import accepted_info
        self.cfg['vla_max_cycles']=1
        bridge=VLABridge(self.c,{'view_num':1,'url':'http://unused','model_path':'/test/model'})
        self.robot.vla=bridge
        navigation=[[i*.125,0.,0.] for i in range(8)]
        def request(endpoint,data=None):
            if endpoint=='/info': return accepted_info()
            if endpoint=='/reset': return {'status':'reset complete'}
            return dict(navigation=navigation,request_id=data['request_id'],task_id=data['task_id'],
                        reference=data['reference'],waypoint_frame='camera_forward_left',waypoint_units='metres_radians')
        with patch.object(bridge,'request',side_effect=request):
            out=self.call('navigate_by_instruction',instruction='forward')
            self.assertEqual(out['status'],'succeeded',out)
            self.assertTrue(out['waypoints'])
            self.assertGreater(self.sensors.pose.x,.1)
            back=self.call('navigate_to_node',target='wp 1')
            self.assertEqual(back['status'],'succeeded',back)
            self.assertEqual(back['returned_to_waypoint'],1)
            self.assertLess(math.hypot(self.sensors.pose.x,self.sensors.pose.y),.013)
            navigation=[[0.,0.,0.] for _ in range(8)]
            stopped=self.call('navigate_by_instruction',instruction='stop here')
            self.assertTrue(stopped['vla_stop_suggested'])
            self.assertEqual(stopped['waypoints'],[])
            before=len(self.sdk.moves)
            bad=self.call('navigate_to_node',target='wp 1')
            self.assertEqual(bad['status'],'failed')
            self.assertEqual(before,len(self.sdk.moves))

    def test_stop_unconfirmed_never_reports_arrival(self):
        self.call('annotate_node',name='Here')
        with patch.object(self.sdk,'stop',return_value=9):
            out=self.call('navigate_to_node',target=0)
        self.assertEqual(out['status'],'failed',out)
        self.assertFalse(out['arrived'])
        self.assertFalse(out['stop_confirmed'])
        self.assertIn('stop_unconfirmed',out['reason'])
        self.assertTrue(self.c.locked)

    def test_invalidated_odometry_leaves_place_images_readable(self):
        image=self.call('observe_forward')
        self.call('annotate_node',name='Start')
        self.sensors.invalidate_pose()
        with patch.object(self.sensors,'fresh',side_effect=AssertionError('historical read')):
            out=self.call('observe_node',place=0)
        self.assertEqual(out['rgb'],image['rgb'])
        before=len(self.sdk.moves)
        failed=self.call('navigate_to_node',target=0)
        self.assertFalse(failed.get('arrived',False))
        self.assertEqual(before,len(self.sdk.moves))
        self.assertFalse(self.call('observe_node')['navigation_valid'])
