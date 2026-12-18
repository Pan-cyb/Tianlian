"""Stationary selection tests without opening a ROS graph or bag."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ros2_ws/tools"))
from extract_y2m_handeye_bag import JOINT_NAMES, stationary_intervals


class StationarySelectionTests(unittest.TestCase):
    def setUp(self):
        self.times = np.arange(301, dtype=np.int64) * 10_000_000 + 1_000_000_000
        self.positions = np.zeros((len(self.times), len(JOINT_NAMES)))

    def test_stopped_window_has_two_sided_coverage(self):
        intervals = stationary_intervals(self.times, self.positions)
        self.assertEqual(len(intervals), 1)
        self.assertGreaterEqual(intervals[0][0], self.times[0] + 550_000_000)
        self.assertLessEqual(intervals[0][1], self.times[-1] - 550_000_000)

    def test_motion_and_missing_data_not_stationary(self):
        self.positions[:, 7] = np.arange(len(self.times)) * .001
        self.assertEqual(stationary_intervals(self.times, self.positions), [])
        keep = (self.times < 2_000_000_000) | (self.times > 3_000_000_000)
        self.assertEqual(stationary_intervals(self.times[keep],
                                              np.zeros((sum(keep), len(JOINT_NAMES)))), [])

    def test_head_change_and_duplicate_stamp_rejected(self):
        self.positions[:, -1] = np.arange(len(self.times)) * .001
        self.assertEqual(stationary_intervals(self.times, self.positions), [])
        self.times[1] = self.times[0]
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            stationary_intervals(self.times, self.positions)


if __name__ == "__main__":
    unittest.main()
