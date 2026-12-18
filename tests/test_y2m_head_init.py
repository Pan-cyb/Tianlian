"""Test reported-pose settling and isolated ROS transport for workcell head init."""

import math
from pathlib import Path
import sys
import unittest

from sensor_msgs.msg import JointState

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ros2_ws/tools"))
from initialize_y2m_head import PitchWindow


class SettlingTests(unittest.TestCase):
    def sample(self, window, elapsed, degrees, stamp=None):
        stamp = 10_000_000_000 + round(elapsed * 1e9) if stamp is None else stamp
        m = JointState(name=["upper"], position=[math.radians(degrees)])
        m.header.stamp.sec, m.header.stamp.nanosec = divmod(stamp, 10**9)
        window.update(m, elapsed, 10_000_000_000 + round(elapsed * 1e9))

    def test_distinct_samples_settle(self):
        w = PitchWindow()
        for i in range(12):
            self.sample(w, i * .1, 25.)
        self.assertTrue(w.stable(1.1))
        self.assertFalse(w.stable(2.0))

    def test_duplicate_or_old_stamps_do_not_settle(self):
        for stamp in (10_000_000_000, 1):
            w = PitchWindow()
            for i in range(20):
                self.sample(w, i * .1, 25., stamp)
            self.assertFalse(w.stable(1.9))

    def test_bad_feedback_breaks_settling(self):
        for angle in (0., math.nan):
            w = PitchWindow()
            for i in range(12):
                self.sample(w, i * .1, 25.)
            self.sample(w, 1.2, angle)
            self.assertFalse(w.stable(1.2))

    def test_gap_or_motion_restarts_settling(self):
        w = PitchWindow()
        for i in range(12):
            self.sample(w, i * .1, 25.)
        self.sample(w, 2., 25.)
        self.assertFalse(w.stable(2.))
        self.sample(w, 2.1, 24.5)
        self.assertFalse(w.stable(2.1))


if __name__ == "__main__":
    unittest.main()
