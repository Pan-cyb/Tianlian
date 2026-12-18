"""Replay the saved head-boundary failure without relaxing arm or torso checks."""

import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ros2_ws/tools"))
from y2m_body_tolerances import (
    HEAD_TOLERANCE_RAD, nonmoving_joint_tolerance,
)
from run_y2m_loading import read
from initialize_y2m_head import PitchWindow
from sensor_msgs.msg import JointState
from run_y2m_full_cycle import check_continuation_state


class BodyToleranceTests(unittest.TestCase):
    def test_saved_25_to_24_4_degree_failure_is_inside_existing_head_contract(self):
        run = (Path(__file__).resolve().parents[1] /
               "outputs/y2m_full_cycle_20261211_192739/loading")
        saved = read(run / "pick_plan/endpoint_state.json")
        current = read(run / "fixture_above_plan/planning_scene.json")["robot_state"]
        before = dict(zip(saved["joint_state"]["name"], saved["joint_state"]["position"]))
        after = dict(zip(current["joint_state"]["name"], current["joint_state"]["position"]))
        delta = abs(before["head_joint2"]-after["head_joint2"])
        self.assertGreater(delta, .01)
        self.assertLess(delta, HEAD_TOLERANCE_RAD)
        check_continuation_state(
            dict(joint_state=dict(name=["head_joint2"], position=[after["head_joint2"]])),
            dict(joint_state=dict(name=["head_joint2"], position=[before["head_joint2"]])))

    def test_only_float_rounding_is_added_to_original_0_6_degree_head_limit(self):
        self.assertLessEqual(HEAD_TOLERANCE_RAD-math.radians(.6), 1.000001e-6)
        for name in ("head_joint1", "head_joint2"):
            self.assertLess(math.radians(.6), nonmoving_joint_tolerance(name))
            self.assertGreater(math.radians(.61), nonmoving_joint_tolerance(name))
        self.assertEqual(nonmoving_joint_tolerance("torso_lift_joint"), .001)
        self.assertEqual(nonmoving_joint_tolerance("left_tl_robot_joint2"), .01)
        self.assertEqual(nonmoving_joint_tolerance("waist_joint"), .01)

    def test_head_pose_settling_accepts_float32_edge_but_not_larger_rotation(self):
        for angle, accepted in ((24.399998743771594, True), (24.38, False)):
            window = PitchWindow()
            for i in range(12):
                stamp = 10_000_000_000 + i*100_000_000
                message = JointState(name=["upper"], position=[math.radians(angle)])
                message.header.stamp.sec, message.header.stamp.nanosec = divmod(stamp, 10**9)
                window.update(message, i*.1, stamp)
            self.assertEqual(window.stable(1.1), accepted)

    def test_larger_head_change_is_still_rejected(self):
        before = dict(joint_state=dict(name=["head_joint2"], position=[math.radians(25)]))
        for angle in (24.38, 23., float("nan")):
            after = dict(joint_state=dict(name=["head_joint2"], position=[math.radians(angle)]))
            with self.assertRaises(ValueError):
                check_continuation_state(after, before)

