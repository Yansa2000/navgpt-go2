import unittest
from navgpt.environment.task_scoring import route_progress, validate_task


class RouteTaskTests(unittest.TestCase):
    def task(self):
        return {"type": "patrol", "checkpoints": [[10, 0, 0], [10, 0, 10], [0, 0, 10]],
                "checkpoint_radius_m": 1, "min_path_length_m": 32,
                "reference_length_m": 40, "order": "either"}

    def test_stationary_start_is_not_a_patrol(self):
        progress = route_progress([[0, 0, 0]], self.task())
        self.assertEqual(progress["completion"], 0)
        self.assertIsNone(progress["completed_at"])

    def test_forward_and_reverse_circuits(self):
        for path in ([[0, 0, 0], [10, 0, 0], [10, 0, 10], [0, 0, 10], [0, 0, 0]],
                     [[0, 0, 0], [0, 0, 10], [10, 0, 10], [10, 0, 0], [0, 0, 0]]):
            self.assertEqual(route_progress(path, self.task())["completion"], 1)

    def test_partial_and_wrong_order_do_not_complete(self):
        task = self.task()
        task['order'] = 'forward'
        progress = route_progress([[0, 0, 0], [10, 0, 10], [10, 0, 0], [0, 0, 10]], task)
        self.assertLess(progress["completion"], 1)

    def test_geodesic_rejects_visit_through_wall(self):
        progress = route_progress([[10, 0, 0]], self.task(), lambda a, b: 100)
        self.assertEqual(progress["visited"], 0)

    def test_bad_annotations(self):
        for fields in ({"checkpoints": []}, {"reference_length_m": 0}, {"min_path_length_m": 0},
                       {"checkpoint_radius_m": float('nan')}, {"order": "random"}):
            task = self.task(); task.update(fields)
            with self.assertRaises(ValueError): validate_task(task)


if __name__ == '__main__':
    unittest.main()
