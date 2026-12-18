"""Calibrated pinhole rays; all transform translations are millimetres."""

import cv2
import numpy as np


def rigid(T):
    T = np.asarray(T, float)
    return bool(
        T.shape == (4, 4)
        and np.isfinite(T).all()
        and np.allclose(T[3], [0, 0, 0, 1], atol=1e-8)
        and np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-5)
        and abs(np.linalg.det(T[:3, :3]) - 1) < 1e-5
    )


def rays(pixels, K, D):
    xy = cv2.undistortPoints(np.asarray(pixels, float).reshape(-1, 1, 2), K, D).reshape(-1, 2)
    return np.column_stack((xy, np.ones(len(xy))))
