"""Check leveling geometry and slowdown without connecting to ROS."""

from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ros2_ws/tools"))
from plan_y2m_hover_trial import (
    horizontal_wrist_rotation, checked_ik_joints, preplanning_scene, main,
    fixture_stage_position,
)
from execute_y2m_checked_hover import slow_trajectory, distance_to_joint_path


class HoverGeometryTests(unittest.TestCase):
    def test_return_is_vertical_80mm_then_right_at_raised_height(self):
        seat = np.array([.635, -.17, .824])
        actual = seat + [.0001, -.0001, .0002]
        lifted = fixture_stage_position(seat, "return_lift", .1, start_xyz=actual)
        np.testing.assert_allclose(lifted-actual, [0., 0., .080])
        shifted = fixture_stage_position(seat, "return_right", .1, start_xyz=lifted)
        self.assertEqual(shifted[2], lifted[2])
        np.testing.assert_allclose(shifted[:2], seat[:2]+[0., -.100])
        self.assertGreater(shifted[2], seat[2]+.079)

    def test_return_geometry_preserves_fixture_offset_and_requires_start(self):
        seat = np.array([.655, -.155, .824])
        offset = [-.02, -.015, 0.]
        high = seat+[0., 0., .08]
        result = fixture_stage_position(seat, "return_right", .1, offset, high)
        np.testing.assert_allclose(result, [.635, -.27, .904])
        for stage in ("return_lift", "return_right"):
            with self.assertRaisesRegex(ValueError, "initial wrist"):
                fixture_stage_position(seat, stage, .1)

    def test_paired_scene_is_loaded_without_live_read_and_keeps_non_arm_state(self):
        from moveit_msgs.msg import PlanningScene
        from rosidl_runtime_py.convert import message_to_ordereddict
        source = PlanningScene(robot_model_name="test_robot")
        source.robot_state.joint_state.name = ["head", "right_arm"]
        source.robot_state.joint_state.position = [.4, .7]
        source.allowed_collision_matrix.default_entry_names = ["tool"]
        source.allowed_collision_matrix.default_entry_values = [False]
        reader = Mock(side_effect=AssertionError("No duplicate scene read"))
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "scene.json"
            file.write_text(json.dumps(message_to_ordereddict(source)))
            loaded = preplanning_scene(file, reader)
        self.assertEqual(message_to_ordereddict(loaded), message_to_ordereddict(source))
        reader.assert_not_called()

    def test_initial_scene_is_read_live_once(self):
        scene = object()
        reader = Mock(return_value=scene)
        self.assertIs(preplanning_scene(None, reader), scene)
        reader.assert_called_once_with()

    def test_scene_reuse_requires_predicted_start_before_connecting(self):
        with self.assertRaises(SystemExit):
            main(["--model", "unused", "--tip-model", "unused", "--output", "/unused",
                  "--planning-scene", "unused", "--tip-z-step-m", "-.12"])

    def test_native_ik_joint_mapping_keeps_right_arm_order(self):
        result = checked_ik_joints(["left", "b", "a"], [9., .2, .1],
                                   ["a", "b"], [-1., -1.], [1., 1.])
        np.testing.assert_allclose(result, [.1, .2])

    def test_native_ik_missing_or_invalid_joint_values_rejected(self):
        for names, values in ((["a"], [0.]), (["a", "a"], [0., 0.]),
                              (["a", "b"], [0., np.nan]),
                              (["a", "b"], [0., 2.])):
            with self.assertRaises(ValueError):
                checked_ik_joints(names, values, ["a", "b"], [-1., -1.], [1., 1.])

    def test_horizontal_rotation_preserves_forward_heading(self):
        for angles in ([5, 80, 15], [-7, 95, -20]):
            original = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
            leveled = horizontal_wrist_rotation(original)
            np.testing.assert_allclose(leveled.T @ leveled, np.eye(3), atol=1e-12)
            self.assertAlmostEqual(np.linalg.det(leveled), 1.)
            self.assertAlmostEqual(abs(leveled[2, 0]), 1.)
            np.testing.assert_allclose(leveled[:2, 2],
                                       original[:2, 2]/np.linalg.norm(original[:2, 2]))
            offset = np.array([0., 0., .2482474])
            tip = np.array([.9, .08, .93])
            old_wrist = tip - original @ offset
            new_wrist = tip - leveled @ offset
            np.testing.assert_allclose(old_wrist + original @ offset,
                                       new_wrist + leveled @ offset)

    def test_vertical_forward_heading_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "vertical"):
            horizontal_wrist_rotation(np.eye(3))

    def test_sparse_path_midpoint_is_not_tracking_failure(self):
        path = np.array([[0.]*7, [.12, -.10, .08, 0., 0., 0., 0.],
                         [.24, -.20, .16, 0., 0., 0., 0.]])
        midpoint = (path[0]+path[1])/2
        self.assertGreater(np.min(np.max(abs(path-midpoint), axis=1)), .05)
        self.assertLess(distance_to_joint_path(path, midpoint), 1e-12)
        midpoint[3] = .06
        self.assertGreater(distance_to_joint_path(path, midpoint), .05)
        self.assertAlmostEqual(distance_to_joint_path(np.zeros((2, 7)), np.ones(7)), 1.)

    def test_slowdown_preserves_path_and_rest_endpoints(self):
        positions = [[0.]*7, [.1]*7, [.2]*7]
        source = dict(joint_trajectory=dict(
            joint_names=[f"right_tl_robot_joint{i}" for i in range(1, 8)],
            points=[dict(positions=q, velocities=[.1 if i == 1 else 0.]*7,
                         accelerations=[.2]*7,
                         time_from_start=dict(sec=i, nanosec=0))
                    for i, q in enumerate(positions)]))
        result = slow_trajectory(source, 4.)
        for i, (before, after) in enumerate(zip(
                source["joint_trajectory"]["points"], result["joint_trajectory"]["points"])):
            self.assertEqual(before["positions"], after["positions"])
            self.assertEqual(before["time_from_start"]["sec"], i)
            self.assertEqual(after["time_from_start"]["sec"], i*4)
            np.testing.assert_allclose(after["velocities"], np.array(before["velocities"])/4)
            np.testing.assert_allclose(after["accelerations"], np.array(before["accelerations"])/16)


if __name__ == "__main__":
    unittest.main()
