"""Place tools against an independently publishing, accelerated measured plant."""
import math
import threading
import time
import unittest
from types import SimpleNamespace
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
    def reverse_history(self, degrees, depth=.7, yaw=0.):
        cfg = config()
        places = Places(cfg)
        places.active = True
        places.path = []
        for i in range(8):
            back = depth * (7-i) / 7
            lateral = back * math.tan(math.radians(degrees))
            x = -back*math.cos(yaw)-lateral*math.sin(yaw)
            y = -back*math.sin(yaw)+lateral*math.cos(yaw)
            places.path.append(Pose(x, y, yaw-math.radians(degrees), float(i), 'odom'))
        return SimpleNamespace(cfg=cfg, places=places), Pose(0, 0, yaw, 10., 'odom')

    def test_reverse_accepts_continuous_history_within_thirty_degree_rear_sector(self):
        for degrees in (-30, -25, 0, 25, 30):
            for yaw in (0., 2.9):
                with self.subTest(degrees=degrees, yaw=yaw):
                    controller, start = self.reverse_history(degrees, yaw=yaw)
                    path = Controller.recorded_reverse_path(controller, start, .6)
                    self.assertAlmostEqual(path[-1][0], -.6*math.cos(yaw))
                    self.assertAlmostEqual(path[-1][1], -.6*math.sin(yaw))

    def test_reverse_rejects_wider_sector_short_history_and_discontinuities(self):
        for degrees, depth in ((-31, .7), (31, .7), (0, .4)):
            with self.subTest(degrees=degrees, depth=depth):
                controller, start = self.reverse_history(degrees, depth)
                with self.assertRaisesRegex(BlockingIOError, '30deg rear sector'):
                    Controller.recorded_reverse_path(controller, start, .6)
        controller, start = self.reverse_history(20)
        controller.places.break_indices = [5]
        with self.assertRaises(BlockingIOError):
            Controller.recorded_reverse_path(controller, start, .6)
        controller, start = self.reverse_history(20)
        controller.places.path[3] = replace(controller.places.path[3], frame_id='different-task')
        with self.assertRaises(BlockingIOError):
            Controller.recorded_reverse_path(controller, start, .6)
        controller, start = self.reverse_history(20)
        controller.places.path[3] = replace(controller.places.path[3], y=2.)
        with self.assertRaises(BlockingIOError):
            Controller.recorded_reverse_path(controller, start, .6)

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
        with self.assertRaisesRegex(ValueError, 'odometry gap'):
            places.plan(0)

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
                        velocity_limits=dict(forward_mps=[-.3,1.],lateral_mps=[-.15,.15],yaw_rps=[-4.,4.]),
                        action_timeout_s=12.,heartbeat_timeout_s=60.,place_snap_radius_m=.08)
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

    def test_place_list_is_only_returned_by_observe_node(self):
        robot = self.robot
        for name, inputs in (
                ('observe_forward', {}),
                ('annotate_node', {'name': 'Start'}),
                ('navigate_relative', {'turn_deg': 0, 'distance_m': .3})):
            out = robot.call('go2__' + name, dict(task_id='task', **inputs))
            self.assertNotIn('places', out)
            self.assertNotIn('places', out.get('observation', {}))
            if name == 'annotate_node':
                self.assertEqual(out, dict(status='succeeded', recorded_place=0, name='Start'))
        listing = robot.call('go2__observe_node', {'task_id': 'task'})
        self.assertEqual(listing['places'][0]['name'], 'Start')
        self.assertEqual(robot.places.plan('Start')['goal'], [0, 0])

    def test_current_anchor_is_distinct_from_graph_node_and_recall_is_read_only(self):
        original=self.call('observe_forward')
        with patch.object(self.sdk,'stop',wraps=self.sdk.stop) as stop:
            labeled=self.call('annotate_node',name='Origin',caption='door',clause=2)
            stop.assert_not_called()
        self.assertEqual(labeled['recorded_place'],0)
        self.assertEqual(labeled, dict(status='succeeded', recorded_place=0, name='Origin'))
        self.move(0,.05)  # Still inside node spacing: naming must preserve the actual new pose.
        named=self.call('annotate_node',name='New anchor',place=0)
        self.assertEqual(named, dict(status='succeeded', recorded_place=0, name='New anchor'))
        self.assertEqual(self.robot.places.labels[0]['anchor'], [0., 0.])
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
        self.assertAlmostEqual(self.sensors.pose.x,self.robot.places.labels[0]['anchor'][0],delta=.013)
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
        self.assertIn('planned_trajectory', back)
        self.assertIn('trajectory', back)
        self.assertEqual(back['target_xy'], self.robot.places.labels[0]['anchor'])
        self.assertLess(math.hypot(self.sensors.pose.x,self.sensors.pose.y),.013)
        # The return must first descend along the vertical arm before crossing the horizontal arm.
        moving=[p for p in motion_record(self.robot)['trajectory'] if p['y']>.05]
        self.assertTrue(moving)
        self.assertTrue(all(abs(p['x']-corner[0])<.04 for p in moving))
        self.assertGreater(back['retraced_m'],.26)
        again=self.call('navigate_to_node',target=end['recorded_place'])
        self.assertEqual(again['status'],'succeeded',again)
        self.assertAlmostEqual(self.sensors.pose.y,self.robot.places.labels[end['recorded_place']]['anchor'][1],delta=.014)
        self.assertTrue(len(self.robot.places.path)>len(original))

    def test_new_instruction_navigates_old_named_places_on_shared_session_map(self):
        self.call('annotate_node', name='Session start')
        self.move(0, .8)
        self.move(90, .8)
        end = self.call('annotate_node', name='Old destination')['recorded_place']
        original = self.robot.places
        path = original.snapshot()[0]
        frame = self.call('observe_node', place=end)
        original.waypoints = [0]
        stopped = self.call('terminate_episode')
        self.assertTrue(stopped['ready_for_next_instruction'])
        self.assertIsNone(original.error)
        self.robot.call('go2__resume_task', dict(task_id='task', new_task_id='next'))
        self.assertIs(self.robot.places, original)
        self.assertIs(self.c.places, original)
        self.assertEqual(original.snapshot()[0][:len(path)], path)
        self.assertFalse(original.waypoints)
        def new_call(tool, **inputs):
            return self.robot.call('go2__'+tool, dict(task_id='next', **inputs))
        self.assertEqual(new_call('observe_node', place=end)['observation_id'], frame['observation_id'])
        self.assertEqual(new_call('observe_node', place=end)['rgb'], frame['rgb'])
        self.assertTrue(new_call('observe_node')['navigation_valid'])
        back = new_call('navigate_to_node', target='Session start')
        self.assertTrue(back['arrived'], back)
        self.assertLess(math.hypot(self.sensors.pose.x, self.sensors.pose.y), .02)
        again = new_call('navigate_to_node', target=end)
        self.assertTrue(again['arrived'], again)
        with self.assertRaisesRegex(ValueError, 'ownership'):
            self.call('navigate_to_node', target=end)

    def test_manual_takeover_keeps_continuously_measured_session_path(self):
        self.call('annotate_node', name='Original start')
        self.move(0, .4)
        original = self.robot.places
        self.call('manual_takeover', source='operator')
        self.c.takeover_stop.join(timeout=1)
        before = len(original.path)
        # The fake plant continues publishing measured motion during takeover.
        self.sdk.move(.1, 0.)
        time.sleep(.06)
        self.sdk.stop()
        self.assertGreater(len(original.path), before)
        self.assertIsNone(original.error)
        self.call('manual_takeover', source='operator', active=False)
        self.assertIs(self.robot.places, original)
        self.assertTrue(self.call('task_state')['takeover_finished'])
        with self.assertRaisesRegex(RuntimeError, 'manual takeover ends'):
            self.robot.call('go2__resume_task', dict(task_id='task', new_task_id='next'))

    def test_resume_rejects_changed_odometry_reference_without_replacing_map(self):
        self.call('annotate_node', name='Original start')
        self.call('terminate_episode')
        self.sdk.close()
        original = self.robot.places
        with self.sensors.lock:
            self.sensors.pose = replace(self.sensors.pose, frame_id='different-odom', received=time.monotonic())
        before = len(self.sdk.moves)
        with self.assertRaisesRegex(RuntimeError, 'odometry frame changed'):
            self.robot.call('go2__resume_task', dict(task_id='task', new_task_id='next'))
        self.assertIs(self.robot.places, original)
        self.assertEqual(self.robot.task_id, 'task')
        self.assertEqual(len(self.sdk.moves), before)
        self.assertTrue(self.call('observe_node', place=0)['rgb'])

    def test_return_merges_curved_odometry_samples_within_short_segment(self):
        points = [(0., 0.), (.12, .025), (.25, .04), (.38, .025), (.50, 0.)]
        with patch.object(self.c, 'segment', wraps=self.c.segment) as segment:
            out = self.c.follow_path(lambda: dict(points=points, goal=points[-1]))
        self.assertTrue(out['arrived'], out)
        self.assertEqual(segment.call_count, 1)
        self.assertEqual(segment.call_args.args[1], .5)
        self.assertNotIn('path_points', segment.call_args.kwargs)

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

    def test_reverse_after_twenty_five_degree_turn_uses_history_sector(self):
        self.move(0, .8)
        self.move(25, 0)
        out = self.call('navigate_relative', turn_deg=0, distance_m=-.35)
        self.assertEqual(out['status'], 'succeeded', out)
        self.assertAlmostEqual(out['actual_forward_m'], -.35, delta=.05)
        self.assertTrue(all(-.30 <= move['vx'] < 0 and move['vyaw'] == 0
                            for move in motion_record(self.robot)['moves']))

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

    def test_return_route_requires_only_rgb(self):
        self.call('annotate_node',name='Start')
        self.move(0,.15)
        with self.sensors.lock:
            self.assertFalse(hasattr(self.sensors.frame, 'depth'))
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
        observed = self.call('observe_forward')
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
