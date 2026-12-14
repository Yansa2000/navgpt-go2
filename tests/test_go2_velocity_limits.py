"""Signed velocity limits apply to complete commands on both transports."""
import math
import unittest
from types import SimpleNamespace
from tests import test_go2_robot as fixture
from navgpt.robot.go2 import SDK


class SignedVelocityTests(unittest.TestCase):
    setUp = fixture.RobotTests.setUp

    def test_all_axes_use_independent_asymmetric_limits(self):
        self.cfg['velocity_limits'] = dict(forward_mps=[-.07,.22],
                                          lateral_mps=[-.11,.16], yaw_rps=[-.2,.4])
        self.c.send(2., -3., vy=4.)
        row = self.c.moves[-1]
        self.assertEqual((row['vx'], row['vy'], row['vyaw']), (.22,.16,-.2))
        self.c.send(-2., 3., vy=-4.)
        row = self.c.moves[-1]
        self.assertEqual((row['vx'], row['vy'], row['vyaw']), (-.07,-.11,.4))
        self.c.send(0., 0., vy=0.)
        self.assertEqual(self.c.moves[-1]['vx'], 0.)

    def test_invalid_velocity_never_reaches_sdk(self):
        for value in (math.nan, math.inf, True):
            for args in ((value,0.,0.), (0.,value,0.), (0.,0.,value)):
                with self.assertRaises(ValueError):
                    self.c.send(args[0], args[1], vy=args[2])
        self.assertFalse(self.sdk.moves)

