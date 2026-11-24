"""Repeated map queries suppress display noise without suppressing new geometry."""
import copy
import json
import unittest
from unittest.mock import patch

from mcp.server.fastmcp import Image
from navgpt.planner.tools import mcp_tools as tools


class MapFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.pose = {'position': [1., 0., 2.], 'rotation_wxyz': [1., 0., 0., 0.], 'heading_rad': 0.}
        self.status = {'seen_cells': 1001, 'seen_area_m2': 0.4,
                       'revisiting_earlier_position': False, 'walked_m': 3.,
                       'you_are_at_px': [20., 30.], 'started_at_px': [10., 10.],
                       'map_extent_m': [6., 6.], 'metres_per_pixel': 0.02}
        self.table = 'places (1): start'
        self.serial = 0
        self.patches = [
            patch.object(tools, '_last_map_delivery', None),
            patch.object(tools, '_last_pose', copy.deepcopy(self.pose)),
            patch.object(tools, '_tool_call_counts', {}),
            patch.object(tools, '_tool_ctx', {'tool': None, 'call': 0}),
            patch.object(tools, '_steps_taken', 0),
            patch.object(tools, '_HAS_PLACES', True),
            patch.object(tools, '_pano'),
            patch.object(tools, '_fetch_map', side_effect=self.fetch),
            patch.object(tools, '_fetch_places', return_value={'places': [{'id': 0}]}),
            patch.object(tools, '_format_places', side_effect=lambda _: self.table),
            patch.object(tools, '_bump_obs'), patch.object(tools, '_live_log'),
        ]
        for p in self.patches: p.start()
        self.addCleanup(lambda: [p.stop() for p in reversed(self.patches)])

    def fetch(self):
        self.serial += 1
        # View IDs, timestamps and PNG encodings can change without new map information.
        return ('PNG-view-' + str(self.serial)).encode(), copy.deepcopy(self.status)

    def assert_full(self, result):
        self.assertIsInstance(result[0], Image)
        self.assertEqual(result[-1], self.table)

    def test_repeat_omits_image_and_places_and_refers_to_last_full_map(self):
        self.assert_full(tools.local_map())
        for _ in range(3):
            result = tools.local_map()
            self.assertEqual(len(result), 1)
            reply = json.loads(result[0])
            self.assertTrue(reply['map_unchanged'])
            self.assertEqual(reply['map_reference'], 'observe_map:1')
            self.assertLess(len(result[0]), 400)
        tools._bump_obs.assert_called_once()
        self.assertEqual(tools._pano.call_count, 4)

    def test_movement_rotation_coverage_route_and_labels_refresh(self):
        self.assert_full(tools.local_map())
        tools._last_pose['position'][0] += .001
        self.assert_full(tools.local_map())
        tools._last_pose['rotation_wxyz'] = [0., 0., 1., 0.]
        self.assert_full(tools.local_map())
        # One new cell matters even when rounded seen_area_m2 remains identical.
        self.status['seen_cells'] += 1
        self.assert_full(tools.local_map())
        self.status['walked_m'] += 5
        self.assert_full(tools.local_map())
        self.table = 'places (1): renamed start'
        self.assert_full(tools.local_map())
        self.assertTrue(json.loads(tools.local_map()[0])['map_unchanged'])
        self.assertEqual(json.loads(tools.local_map()[0])['map_reference'], 'observe_map:6')

    def test_other_tool_restores_map_after_newest_image_batch_changes(self):
        self.assert_full(tools.local_map())
        tools._tool_enter('observe_panorama')
        self.assert_full(tools.local_map())

    def test_old_service_without_exact_coverage_never_suppresses(self):
        self.status.pop('seen_cells')
        self.assert_full(tools.local_map())
        self.assert_full(tools.local_map())

    def test_failed_query_does_not_mark_a_map_as_delivered(self):
        with patch.object(tools, '_fetch_map', return_value=(None, 'temporary error')):
            self.assertIn('map unavailable', tools.local_map()[0])
        self.assertIsNone(tools._last_map_delivery)
        self.assert_full(tools.local_map())


if __name__ == '__main__':
    unittest.main()
