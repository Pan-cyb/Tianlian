"""No ROS graph or robot needed: validate the comparison's route splitting rules."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest

from geometry_msgs.msg import Pose

TOOLS = Path(__file__).resolve().parents[1] / "ros2_ws/tools"
sys.path.insert(0, str(TOOLS))
from compare_y2m_handle import batches, load_route, smoke_route, validate


class ComparisonRules(unittest.TestCase):
    def setUp(self):
        self.start = Pose()
        self.start.orientation.w = 1.
        self.stages = smoke_route(self.start)

    def test_baseline_stops_and_pilz_blends_only_free_junction(self):
        validate(self.start, self.stages)
        self.assertEqual([len(b) for b in batches(self.stages, False)], [1, 1, 1])
        self.assertEqual([len(b) for b in batches(self.stages, True)], [2, 1])

    def test_no_blend_into_guarded_descent(self):
        self.stages[1].blend_m = .003
        with self.assertRaisesRegex(ValueError, "free-space"):
            validate(self.start, self.stages)

    def test_oversized_radius_rejected(self):
        self.stages[0].blend_m = .040
        with self.assertRaisesRegex(ValueError, "radius too large"):
            validate(self.start, self.stages)

    def test_overlapping_radii_rejected(self):
        stages = deepcopy(self.stages)
        stages[2].phase = "free"
        stages[0].blend_m = .026
        stages[1].blend_m = .021
        with self.assertRaisesRegex(ValueError, "intersects"):
            validate(self.start, stages)

    def test_template_is_not_a_validated_route(self):
        with self.assertRaisesRegex(ValueError, "supply a verified wrist pose"):
            load_route(TOOLS / "y2m_handle_route.template.json")


if __name__ == "__main__":
    unittest.main()
