"""Synthetic eye-to-hand recovery and degeneracy checks; no ROS graph."""

from pathlib import Path
import sys
import unittest

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ros2_ws/tools"))
from solve_y2m_handeye import fit, geometry_diagnostics


def transform(angles, translation):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
    result[:3, 3] = translation
    return result


def samples(shared_orientation=False):
    X = transform([160., 0., -85.], [.4, 0., 1.2])
    Y = transform([11., -7., 16.], [.035, -.018, .08])
    objects = np.array([[x * .01, y * .01, 0.] for y in range(4) for x in range(5)])
    K = np.array([[610., 0., 320.], [0., 605., 240.], [0., 0., 1.]])
    D = np.zeros(5)
    translations = [[-.06, -.04, .58], [.055, -.035, .62], [-.045, .045, .66],
                    [.06, .04, .56], [-.02, -.055, .70], [.025, .055, .64],
                    [-.07, .015, .61], [.07, -.01, .68], [0., 0., .54]]
    angles = [[-18, -14, -20], [20, -10, 15], [-12, 22, 30], [25, 18, -25],
              [-24, 8, 20], [10, -24, -15], [28, -18, 8], [-20, -22, -30], [5, 25, -5]]
    rows = []
    for i, (a, t) in enumerate(zip(angles, translations)):
        C = transform([8, -12, 17] if shared_orientation else a, t)
        G = X @ C @ np.linalg.inv(Y)
        points = cv2.projectPoints(
            objects, cv2.Rodrigues(C[:3, :3])[0], C[:3, 3], K, D,
        )[0].reshape(-1, 2)
        assert np.all((objects @ C[:3, :3].T + C[:3, 3])[:, 2] > 0)
        assert np.all((points > 0) & (points < [640, 480]))
        rows.append(dict(pose_id=f"pose_{i:03}", image=f"synthetic_{i}.png",
                         G=G, C=C, points=points, objects=objects, K=K, D=D))
    return rows, X, Y


class HandEyeSolverTests(unittest.TestCase):
    def test_noiseless_pixels_recover_transform_direction_and_metres(self):
        rows, X, Y = samples()
        result = fit(rows)
        x, y = np.array(result["T_base_camera_m"]), np.array(result["T_wrist_board_m"])
        for expected, actual in ((X, x), (Y, y)):
            delta = np.linalg.inv(expected) @ actual
            self.assertLess(np.linalg.norm(delta[:3, 3]), 5e-4)
            self.assertLess(np.degrees(Rotation.from_matrix(delta[:3, :3]).magnitude()), .05)
        self.assertLess(result["reprojection_rms_px"], .02)
        self.assertEqual(len(result["per_pose"]), len(rows))
        for row in rows:
            np.testing.assert_allclose(np.linalg.inv(x) @ row["G"] @ y, row["C"], atol=5e-4)

    def test_diverse_rotation_axes_have_full_translation_rank(self):
        rows, _, _ = samples()
        diagnostics = geometry_diagnostics(rows)
        self.assertEqual(diagnostics["rotation_translation_rank"], 3)
        self.assertTrue(diagnostics["sufficient_rotation_axes"])
        singular = diagnostics["rotation_translation_singular_values"]
        self.assertGreaterEqual(singular[-1] / singular[0], .03)

    def test_shared_orientation_and_single_axis_motion_are_rejected(self):
        rows, _, _ = samples(shared_orientation=True)
        self.assertFalse(geometry_diagnostics(rows)["sufficient_rotation_axes"])
        with self.assertRaisesRegex(ValueError, "rotation"):
            fit(rows)
        for i, row in enumerate(rows):
            row["G"] = transform([0., 0., i * 5.], row["G"][:3, 3])
        self.assertEqual(geometry_diagnostics(rows)["rotation_translation_rank"], 2)
        with self.assertRaisesRegex(ValueError, "rotation"):
            fit(rows)


if __name__ == "__main__":
    unittest.main()
