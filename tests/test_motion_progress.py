import json
import unittest
from unittest.mock import patch

from navgpt.planner.tools import mcp_tools as tools


class MotionProgressTests(unittest.TestCase):
    def setUp(self):
        self.reply = {"walked_m": 0., "blocked": True, "step_count": 1,
                      "steps_used": 1, "truncated": False, "terminated": False}
        self.patches = [
            patch.object(tools, "_move_progress", {"zero_streak": 0, "failed_actions": set()}),
            patch.object(tools, "_episode_over", False), patch.object(tools, "_steps_taken", 0),
            patch.object(tools, "_end_reason", ""), patch.object(tools, "_HAS_PLACES", False),
            patch.object(tools, "MOVE_VIEW", False), patch.object(tools, "_frame_here"),
            patch.object(tools, "_live_log"), patch.object(tools, "_pano", return_value={}),
            patch.object(tools, "_call", side_effect=lambda *a: dict(self.reply)),
        ]
        for p in self.patches:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in reversed(self.patches)])

    def move(self, angle=-90, distance=10):
        return json.loads(tools.move(angle, distance)[0])

    def fail_twice(self):
        self.move()
        out = self.move()
        self.assertEqual(out["consecutive_zero_progress_moves"], 2)
        self.assertIn("required_action", out)

    def test_repeated_failure_is_rejected_before_any_new_environment_action(self):
        self.fail_twice()
        for _ in range(5):
            out = self.move()
            self.assertTrue(out["action_rejected"])
            self.assertEqual(out["actions_executed"], [])
        self.assertEqual(tools._call.call_count, 2)

    def test_equivalent_angle_does_not_bypass_guard(self):
        self.fail_twice()
        self.assertTrue(self.move(angle=270)["action_rejected"])

    def test_shorter_distance_or_other_direction_can_execute(self):
        self.fail_twice()
        self.assertNotIn("action_rejected", self.move(distance=1))
        self.assertNotIn("action_rejected", self.move(angle=0))
        self.assertEqual(tools._call.call_count, 4)

    def test_explicit_inspection_authorizes_a_new_attempt(self):
        self.fail_twice()
        tools._tool_enter("observe_panorama")
        self.assertNotIn("action_rejected", self.move())
        self.assertEqual(tools._call.call_count, 3)

    def test_successful_recovery_clears_old_failure(self):
        self.fail_twice()
        self.reply["walked_m"] = .5
        self.reply["blocked"] = False
        self.move(distance=1)
        self.assertNotIn("action_rejected", self.move())

    def test_budget_feedback_is_terminal_and_not_an_obstacle(self):
        self.reply.update(walked_m=2.75, blocked=False, truncated=True, budget_exhausted=True,
                          steps_used=11, step_count=tools.STEP_BUDGET)
        out = self.move()
        self.assertTrue(out["budget_exhausted"] and out["episode_over"])
        self.assertFalse(out["blocked"])
        self.assertEqual(out["end_reason"], "step_budget_exhausted")
