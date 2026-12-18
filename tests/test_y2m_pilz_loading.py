"""Geometry/contract checks for isolated Pilz review; no ROS graph."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ros2_ws/tools"))
from plan_y2m_pilz_place import (
    place_waypoints, build_request, normalize_sequence_knots, validate_path, JOINTS,
)


class PilzLoadingTests(unittest.TestCase):
    def setUp(self):
        self.start = dict(joint_state=dict(name=["joint"], position=[0.]))
        self.origin = np.eye(4)
        self.origin[:3, 3] = [.8, 0., .8]
        self.above = np.eye(4)
        self.above[:3, 3] = [.65, -.15, .924]
        self.seat = self.above.copy()
        self.seat[2, 3] -= .100
        self.fk = lambda state: self.origin

    def test_blend_keeps_original_two_segments_and_stops_at_seat(self):
        points = place_waypoints(self.fk, self.start, self.above, self.seat, .005, .04)
        self.assertEqual([p[1] for p in points], [.005, 0.])
        np.testing.assert_array_equal(points[1][0], self.seat)
        self.assertAlmostEqual(points[1][0][0, 3], self.seat[0, 3])
        req = build_request(points, self.start)
        self.assertEqual(len(req.request.items), 2)
        self.assertEqual(req.request.items[0].req.start_state.joint_state.name, ["joint"])
        self.assertEqual(req.request.items[1].req.start_state.joint_state.name, [])

    def test_invalid_blend_or_guard_is_rejected(self):
        for radius, guard in ((.1, .04), (-.1, .04), (.005, .101)):
            with self.assertRaises(ValueError):
                place_waypoints(self.fk, self.start, self.above, self.seat, radius, guard)

    def test_duplicate_stationary_knots_removed_without_changing_duration(self):
        points = [dict(positions=[0.], velocities=[0.], accelerations=[1.],
                       time_from_start=dict(sec=t, nanosec=0)) for t in (0, 1, 1, 2)]
        result = normalize_sequence_knots(dict(joint_trajectory=dict(points=points)))
        self.assertEqual(len(result["joint_trajectory"]["points"]), 3)
        points[2]["positions"] = [.1]
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            normalize_sequence_knots(dict(joint_trajectory=dict(points=points)))

    def test_entry_check_allows_low_transfer_start_but_rejects_sideways_entry(self):
        start = dict(joint_state=dict(name=JOINTS,
                     position=[*self.origin[:3, 3], 0., 0., 0., 0.]))
        def fk(state):
            matrix = np.eye(4)
            matrix[:3, 3] = state["joint_state"]["position"][:3]
            return matrix
        guard = self.seat.copy()
        guard[2, 3] += .04
        matrices = [self.origin, self.above, self.seat]
        points = [dict(positions=[*matrix[:3, 3], 0., 0., 0., 0.],
                       velocities=[0.]*7, accelerations=[0.]*7,
                       time_from_start=dict(sec=i, nanosec=0))
                  for i, matrix in enumerate(matrices)]
        path = dict(joint_trajectory=dict(joint_names=JOINTS, points=points))
        validate_path(path, start, fk, self.seat, guard)
        points[1]["positions"][0] += .02
        with self.assertRaisesRegex(ValueError, "vertical fixture entry"):
            validate_path(path, start, fk, self.seat, guard)


if __name__ == "__main__":
    unittest.main()
