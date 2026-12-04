"""Repeated translation commands require independent, post-command feedback."""
from types import SimpleNamespace
import unittest

from navgpt.robot.progress import TranslationStallDetector


class TranslationStallTests(unittest.TestCase):
    def setUp(self):
        self.detector = TranslationStallDetector({'max_age_s': 100., 'no_progress_command_count': 10})
        self.pose = SimpleNamespace(x=0., y=0.)

    def sample(self, sent, *, stamp=None, vx=.6, vy=0., yaw=0., speed=0., position=0.):
        self.pose.x = position
        record = dict(sent_monotonic=float(sent), vx=vx, vy=vy, vyaw=yaw, return_code=0,
                      feedback=dict(sampled_monotonic=sent-.1 if stamp is None else stamp,
                                    velocity=[speed, 0., 0.]))
        return self.detector.observe(record, self.pose)

    def test_triggers_on_tenth_matched_sample_including_reverse_and_lateral(self):
        for vx, vy in ((.6, 0.), (-.3, 0.), (0., .2)):
            with self.subTest(vx=vx, vy=vy):
                self.setUp()
                # The first sample predates the first command and cannot count.
                for sent in range(1, 11):
                    self.assertFalse(self.sample(sent, vx=vx, vy=vy, speed=.005))
                self.assertEqual(self.detector.count, 9)
                self.assertTrue(self.sample(11, vx=vx, vy=vy, speed=.005))
                self.assertEqual(self.detector.count, 10)

    def test_same_feedback_sample_is_not_counted_more_than_once(self):
        self.sample(1)
        self.sample(2)
        for sent in range(3, 20):
            self.assertFalse(self.sample(sent, stamp=1.9))
        self.assertEqual(self.detector.count, 1)

    def test_delayed_sample_matches_an_earlier_command_only_once(self):
        for sent in range(1, 6):
            self.assertFalse(self.sample(sent, stamp=.5))
        self.assertEqual(self.detector.count, 0)
        self.assertFalse(self.sample(6, stamp=2.5))
        self.assertEqual(self.detector.count, 1)

    def test_motion_or_material_command_change_resets_count(self):
        for sent in range(1, 8):
            self.sample(sent)
        self.assertFalse(self.sample(8, speed=.1))
        self.assertEqual(self.detector.count, 0)
        self.sample(9)
        self.assertFalse(self.sample(10, vx=-.6))
        self.assertEqual(self.detector.count, 0)

    def test_small_command_variations_count_as_similar(self):
        for sent in range(1, 11):
            self.assertFalse(self.sample(sent, vx=.6+.02*(sent % 2), yaw=.01*(sent % 2)))
        self.assertTrue(self.sample(11, vx=.62))

    def test_measured_displacement_prevents_false_zero_velocity_stall(self):
        for sent in range(1, 30):
            self.assertFalse(self.sample(sent, position=.05*sent))

    def test_velocity_pulses_with_zero_net_translation_still_count_as_stalled(self):
        for sent in range(1, 11):
            self.assertFalse(self.sample(sent, speed=.07 if sent % 2 else .001, position=0.))
        self.assertTrue(self.sample(11, speed=.07, position=0.))
        self.assertEqual(self.detector.speed_source, 'net odometry')

    def test_rotation_is_not_translation_stall(self):
        for sent in range(1, 30):
            self.assertFalse(self.sample(sent, vx=0., yaw=.3))
        self.assertEqual(self.detector.count, 0)

    def test_missing_and_stale_velocity_feedback_does_not_authorize_a_stall(self):
        for sent in range(1, 8):
            self.sample(sent)
        record = dict(sent_monotonic=8., vx=.6, vyaw=0., return_code=0, feedback={})
        self.assertFalse(self.detector.observe(record, self.pose))
        self.assertEqual(self.detector.count, 0)
        self.detector.max_age = .1
        for sent in range(9, 30):
            self.assertFalse(self.sample(sent, stamp=sent-1))
