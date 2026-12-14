"""Minimum explicit requests preserve direction, zero stops and route endpoints."""
import math
import unittest
from unittest.mock import patch

import yaml
from navgpt.robot.config import validate_config
from navgpt.planner.observation_payload import action_summary
from tests import test_go2_robot as fixture


class MinimumMotionTests(unittest.TestCase):
    setUp = fixture.RobotTests.setUp

    def configure(self):
        self.cfg.update(min_turn_deg=15., min_forward_m=1., min_lateral_m=.3)
        self.cfg['velocity_limits']['lateral_mps'] = [-1., 1.]

    def test_turns_preserve_sign_and_larger_requests(self):
        self.configure()
        for requested, target in ((2.,15.),(-2.,-15.),(15.,15.),(30.,30.)):
            with self.subTest(requested=requested):
                out = self.c.execute(requested,0)
                self.assertEqual(out['status'],'succeeded',out)
                self.assertEqual(out['requested_motion']['turn_deg'],requested)
                self.assertEqual(out['target_motion']['turn_deg'],target)
                self.assertAlmostEqual(out['actual_turn_deg'],target,
                                       delta=math.degrees(self.cfg['yaw_tolerance_rad']))

    def test_forward_promotes_small_requests_and_preserves_larger_requests(self):
        self.configure()
        for requested, target in ((.1,1.),(1.,1.),(1.3,1.3)):
            with self.subTest(requested=requested):
                out = self.c.execute(0,requested)
                self.assertEqual(out['status'],'succeeded',out)
                self.assertEqual(out['target_motion']['distance_m'],target)
                self.assertAlmostEqual(out['actual_distance_m'],target,
                                       delta=self.cfg['position_tolerance_m'])

    def test_lateral_preserves_direction_and_larger_requests(self):
        self.configure()
        for requested, target in ((.1,.3),(-.1,-.3),(.3,.3),(.5,.5)):
            with self.subTest(requested=requested):
                out = self.c.execute(0,0,lateral_m=requested)
                self.assertEqual(out['status'],'succeeded',out)
                self.assertEqual(out['target_motion']['lateral_m'],target)
                self.assertAlmostEqual(out['actual_lateral_m'],target,
                                       delta=self.cfg['position_tolerance_m'])

    def test_zero_request_remains_stationary(self):
        self.configure()
        out = self.c.execute(0,0)
        self.assertEqual(out['status'],'succeeded',out)
        self.assertEqual(out['requested_motion'],out['target_motion'])
        self.assertEqual(out['moves'],[])
        self.assertEqual(self.sdk.moves,[])

    def test_robot_exposes_minimums_before_motion_and_reports_promoted_target(self):
        self.configure()
        robot = fixture.Robot(self.c,self.sensors)
        self.addCleanup(robot.close)
        robot.call('go2__begin_task',dict(task_id='minimum-test'))
        observation = robot.call('go2__observe_forward',dict(task_id='minimum-test'))
        self.assertEqual(observation['capabilities']['minimum_motion'],
                         dict(turn_deg=15.,forward_m=1.,lateral_m=.3))
        out = robot.call('go2__navigate_relative',dict(task_id='minimum-test',turn_deg=0,distance_m=.1))
        self.assertEqual(out['status'],'succeeded',out)
        self.assertEqual(out['requested_motion']['distance_m'],.1)
        self.assertEqual(out['target_motion']['distance_m'],1.)

    def test_combined_turn_and_forward_are_promoted_independently(self):
        self.configure()
        out = self.c.execute(-2,.1)
        self.assertEqual(out['status'],'succeeded',out)
        self.assertEqual(out['target_motion'],dict(turn_deg=-15.,distance_m=1.,lateral_m=0.))
        summary = action_summary(dict(action_id=1,status='succeeded',result=out))
        self.assertEqual(summary['result']['target_motion'],out['target_motion'])
        self.assertEqual(summary['result']['requested_motion'],out['requested_motion'])

    def test_scan_uses_minimum_angle(self):
        self.configure()
        out = self.c.execute(-2,0,scan=True)
        self.assertEqual(out['status'],'succeeded',out)
        self.assertEqual(out['target_motion']['turn_deg'],-15.)
        self.assertEqual(out['target_motion']['distance_m'],0)

    def test_reverse_keeps_requested_distance_and_path_check(self):
        self.configure()
        with patch.object(self.c,'recorded_reverse_path') as coverage:
            out = self.c.execute(0,-.1)
        coverage.assert_called_once()
        self.assertEqual(coverage.call_args.args[1],.1)
        self.assertEqual(out['status'],'succeeded',out)
        self.assertEqual(out['target_motion']['distance_m'],-.1)
        self.assertAlmostEqual(out['actual_forward_m'],-.1,delta=self.cfg['position_tolerance_m'])

    def test_internal_waypoint_segment_is_not_inflated(self):
        self.configure()
        self.c.execute(0,0)
        self.c.segment(4,.1)
        self.assertLess(math.hypot(self.sensors.pose.x,self.sensors.pose.y),.2)
        self.assertLess(abs(math.degrees(self.c.executed_turn)),6)
        self.assertTrue(self.c.moves)

    def test_thresholds_are_explicit_finite_and_validated(self):
        self.configure()
        validate_config(self.cfg)
        for key in ('min_turn_deg','min_forward_m','min_lateral_m'):
            missing = dict(self.cfg)
            missing.pop(key)
            with self.subTest(key=key), self.assertRaisesRegex(ValueError,key):
                validate_config(missing)
            for value in (0,-1,True,float('nan'),float('inf')):
                with self.subTest(key=key,value=value), self.assertRaisesRegex(ValueError,key):
                    validate_config(dict(self.cfg,**{key:value}))
        with self.assertRaisesRegex(ValueError,'min_turn_deg'):
            validate_config(dict(self.cfg,min_turn_deg=361))
        configured = yaml.safe_load((fixture.ROOT/'configs/experiments/go2.example.yaml').read_text())['robot']
        self.assertEqual([configured[key] for key in ('min_turn_deg','min_forward_m','min_lateral_m')],
                         [15.,1.,.3])
