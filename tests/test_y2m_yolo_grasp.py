"""Offline tests for the pure Y2M YOLO grasp preview API."""

from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ros2_ws/tools"))
from preview_y2m_yolo_grasp import build_preview

SHAPE = (480, 640, 3)
K = np.array([[500., 0., 320.], [0., 500., 240.], [0., 0., 1.]])
D = np.zeros(5)
T_BOARD_CAMERA = np.diag([1., -1., -1., 1.])
T_BOARD_CAMERA[:3, 3] = [0., 0., 1.]


def transform(rotation, translation):
    value = np.eye(4)
    value[:3, :3], value[:3, 3] = rotation, translation
    return value


def project(point_board):
    camera = T_BOARD_CAMERA[:3, :3].T @ (
        np.asarray(point_board) - T_BOARD_CAMERA[:3, 3]
    )
    return [500. * camera[0] / camera[2] + 320.,
            500. * camera[1] / camera[2] + 240.]


class Y2MYoloGraspPreviewTests(unittest.TestCase):
    def setUp(self):
        yaw = math.radians(30.)
        self.grasp = np.array([.10, .04, 0.])
        half_axis = .04 * np.array([math.cos(yaw), math.sin(yaw), 0.])
        self.points = dict(
            grasp=self.grasp, wide=self.grasp + half_axis, narrow=self.grasp - half_axis
        )
        keypoints = [project(self.points[name]) for name in ("grasp", "wide", "narrow")]
        pixels = np.asarray(keypoints)
        lo, hi = np.floor(pixels.min(0) - 12.), np.ceil(pixels.max(0) + 12.)
        self.detection = dict(
            class_id=1, confidence=.9, box=[*lo, *hi], keypoints=keypoints,
            keypoint_confidence=[.95] * 3,
        )
        self.T_base_board = transform(
            Rotation.from_euler("z", 90, degrees=True).as_matrix(), [.4, -.2, .3]
        )
        self.T_wrist_tcp = transform(
            Rotation.from_euler("y", 35, degrees=True).as_matrix(), [.02, -.03, .08]
        )
        self.q0 = Rotation.from_euler("x", 60, degrees=True).as_quat().tolist()
        self.calibration = dict(
            T_base_board_m=self.T_base_board.tolist(),
            T_wrist_tcp_m=self.T_wrist_tcp.tolist(),
            tcp_orientation_board_xyzw_at_zero_yaw=self.q0,
            pregrasp_clearance_m=.12,
            keypoint_plane_z_m=0.,
            verification=dict(
                base_board=True, wrist_tcp=True, grasp_orientation=True,
                keypoint_plane=True,
            ),
            calibration_id="synthetic-y2m-test",
        )

    def build(self, detections=None, calibration=None, plane_z_m=0., **overrides):
        args = dict(
            detections=[deepcopy(self.detection)] if detections is None else detections,
            image_shape=SHAPE, K=K.copy(), D=D.copy(),
            T_board_camera_m=T_BOARD_CAMERA.copy(), plane_z_m=plane_z_m,
            robot_calibration=calibration,
        )
        args.update(overrides)
        return build_preview(**args)

    def assert_blocked(self, result):
        self.assertIs(result["preview_only"], True)
        self.assertIs(result["execution_allowed"], False)
        self.assertIsNone(result["robot_targets"])
        self.assertIsNone(result["approach_route"])
        self.assertTrue(result["blockers"])

    def assert_bad_calibration(self, calibration):
        try:
            result = self.build(calibration=calibration)
        except (TypeError, ValueError):
            return
        self.assert_blocked(result)

    def test_board_localization_is_metric_and_json_safe_without_calibration(self):
        result = self.build()
        json.dumps(result, allow_nan=False)
        self.assert_blocked(result)
        localization = result["localization"]
        self.assertEqual(localization["frame_id"], "y2m_board")
        np.testing.assert_allclose(localization["position_m"], self.grasp, atol=1e-9)
        self.assertAlmostEqual(localization["yaw_deg"], 30., places=8)
        self.assertEqual(set(localization["keypoints_m"]), set(self.points))
        for name in self.points:
            np.testing.assert_allclose(
                localization["keypoints_m"][name], self.points[name], atol=1e-9
            )

    def test_verified_calibration_composes_wrist_targets_and_compare_route(self):
        result = self.build(calibration=deepcopy(self.calibration))
        self.assertEqual(result["blockers"], [])
        self.assertIs(result["execution_allowed"], False)
        board_tcp = transform(
            Rotation.from_euler("z", 30, degrees=True).as_matrix()
            @ Rotation.from_quat(self.q0).as_matrix(),
            self.grasp,
        )
        board_pre_tcp = board_tcp.copy()
        board_pre_tcp[:3, 3] += [0., 0., .12]
        expected = dict(
            grasp=self.T_base_board @ board_tcp @ np.linalg.inv(self.T_wrist_tcp),
            pregrasp=self.T_base_board @ board_pre_tcp @ np.linalg.inv(self.T_wrist_tcp),
        )
        for name, matrix in expected.items():
            actual = result["robot_targets"][name]
            np.testing.assert_allclose(actual["xyz_m"], matrix[:3, 3], atol=1e-9)
            np.testing.assert_allclose(
                Rotation.from_quat(actual["quaternion_xyzw"]).as_matrix(),
                matrix[:3, :3], atol=1e-9,
            )
        delta = (np.asarray(result["robot_targets"]["pregrasp"]["xyz_m"])
                 - np.asarray(result["robot_targets"]["grasp"]["xyz_m"]))
        np.testing.assert_allclose(
            delta, self.T_base_board[:3, :3] @ [0., 0., .12], atol=1e-9
        )
        route = result["approach_route"]
        self.assertEqual(
            (route["preview_only"], route["frame"], route["target_link"]),
            (True, "base_link", "right_tl_robot_link7"),
        )
        self.assertEqual(set(route["operations"]), {"load"})
        self.assertEqual(len(route["operations"]["load"]), 2)
        for row, name in zip(route["operations"]["load"], ("pregrasp", "grasp")):
            self.assertIn(row["planner"], {"LIN", "PTP", "OMPL"})
            self.assertIn(row["phase"], {"free", "guarded"})
            self.assertEqual(row["blend_m"], 0.)
            np.testing.assert_allclose(row["xyz_m"], result["robot_targets"][name]["xyz_m"])
            np.testing.assert_allclose(
                Rotation.from_quat(row["quaternion_xyzw"]).as_matrix(),
                Rotation.from_quat(
                    result["robot_targets"][name]["quaternion_xyzw"]
                ).as_matrix(),
            )
        json.dumps(result, allow_nan=False)

    def test_every_calibration_field_and_verification_is_required(self):
        fields = (
            "T_base_board_m", "T_wrist_tcp_m",
            "tcp_orientation_board_xyzw_at_zero_yaw", "pregrasp_clearance_m",
            "keypoint_plane_z_m", "verification", "calibration_id",
        )
        for field in fields:
            with self.subTest(missing=field):
                calibration = deepcopy(self.calibration)
                del calibration[field]
                self.assert_bad_calibration(calibration)
        for field in ("base_board", "wrist_tcp", "grasp_orientation", "keypoint_plane"):
            with self.subTest(unverified=field):
                calibration = deepcopy(self.calibration)
                calibration["verification"][field] = False
                result = self.build(calibration=calibration)
                self.assert_blocked(result)
                self.assertIsNotNone(result["localization"])

    def test_zero_multiple_and_low_quality_b_detections_are_blocked(self):
        cases = [[], [deepcopy(self.detection), deepcopy(self.detection)]]
        for field, value in (("confidence", .499), ("keypoint_confidence", [.95, .699, .95])):
            detection = deepcopy(self.detection)
            detection[field] = value
            cases.append([detection])
        short = deepcopy(self.detection)
        short["keypoints"][1] = (np.asarray(short["keypoints"][2]) + [11.9, 0.]).tolist()
        cases.append([short])
        for detections in cases:
            with self.subTest(count=len(detections)):
                with self.assertRaises(ValueError):
                    self.build(detections=detections, calibration=self.calibration)

    def test_explicit_roi_selects_target_without_hiding_full_image_ambiguity(self):
        other = deepcopy(self.detection)
        other["keypoints"] = (np.asarray(other["keypoints"]) - [200., 0.]).tolist()
        other["box"] = (np.asarray(other["box"]) - [200., 0., 200., 0.]).tolist()
        detections = [other, self.detection]
        with self.assertRaisesRegex(ValueError, "found 2"):
            self.build(detections=detections)
        result = self.build(detections=detections, roi_xywh=[300, 150, 150, 150])
        np.testing.assert_allclose(result["localization"]["position_m"], self.grasp)
        self.assert_blocked(result)
        for roi in ([0, 0, 641, 480], [-1, 0, 10, 10], [0, 0, 0, 10]):
            with self.assertRaisesRegex(ValueError, "ROI"):
                self.build(roi_xywh=roi)

    def test_threshold_values_are_inclusive(self):
        detection = deepcopy(self.detection)
        detection["confidence"], detection["keypoint_confidence"] = .5, [.7] * 3
        detection["keypoints"][1] = (
            np.asarray(detection["keypoints"][2]) + [12., 0.]
        ).tolist()
        self.assertEqual(self.build(detections=[detection])["localization"]["frame_id"],
                         "y2m_board")

    def test_invalid_geometry_and_calibration_values_are_rejected(self):
        scaled, bad_row = T_BOARD_CAMERA.copy(), T_BOARD_CAMERA.copy()
        scaled[0, 0], bad_row[3, 0] = 1.1, .1
        bad_k, bad_d = K.copy(), D.copy()
        bad_k[0, 0], bad_d[0] = math.nan, math.inf
        invalid = (
            dict(T_board_camera_m=scaled), dict(T_board_camera_m=bad_row),
            dict(K=bad_k), dict(K=np.eye(4)), dict(D=bad_d),
            dict(plane_z_m=math.nan), dict(plane_z_m=math.inf),
        )
        for overrides in invalid:
            with self.subTest(overrides=tuple(overrides)):
                with self.assertRaises((TypeError, ValueError)):
                    self.build(**overrides)
        mutations = (
            ("T_base_board_m", (0, 0), 2.), ("T_wrist_tcp_m", (3, 1), .2),
            ("tcp_orientation_board_xyzw_at_zero_yaw", None, [0.] * 4),
            ("tcp_orientation_board_xyzw_at_zero_yaw", 0, math.nan),
            ("pregrasp_clearance_m", None, -.001),
            ("pregrasp_clearance_m", None, math.inf), ("calibration_id", None, ""),
            ("target_link", None, "rb1_tip"), ("keypoint_plane_z_m", None, .01),
        )
        for field, index, value in mutations:
            calibration = deepcopy(self.calibration)
            if index is None:
                calibration[field] = value
            elif isinstance(index, tuple):
                calibration[field][index[0]][index[1]] = value
            else:
                calibration[field][index] = value
            self.assert_bad_calibration(calibration)

    def test_any_finite_plane_is_allowed_only_when_intersection_is_in_front(self):
        self.assertAlmostEqual(self.build(plane_z_m=-.2)["localization"]["position_m"][2], -.2)
        with self.assertRaises((TypeError, ValueError)):
            self.build(plane_z_m=1.1)


if __name__ == "__main__":
    unittest.main()
