"""Decoded Tag axes and fixed-plane fixture fit, shared by all workpieces."""

import cv2
import numpy as np
from .projection_geometry import rays, rigid


def project(points, K, D, C):
    camera = (np.asarray(points, float) - C[:3, 3]) @ C[:3, :3]
    if np.any(camera[:, 2] <= 0):
        raise ValueError("fixture geometry behind camera")
    return cv2.projectPoints(camera, np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2)


def from_corners(corners, K, D, C, settings, top_z_mm):
    """Fit marker XY on the known top plane; offset in marker, never world XY."""
    corners = np.asarray(corners, float).reshape(4, 2)
    if not rigid(C):
        raise ValueError("invalid camera-to-base transform")
    side = float(settings["marker_size_mm"])
    offset = np.asarray(settings["fixture_center_in_tag_mm"], float)
    if (
        not np.isfinite(side)
        or side <= 0
        or not np.isfinite(top_z_mm)
        or not np.isfinite(corners).all()
        or offset.shape != (3,)
        or not np.isfinite(offset).all()
        or offset[2] != 0
    ):
        raise ValueError("positive marker size and coplanar fixture offset required")
    axes = settings.get("axes")
    if axes not in ("printed_x_right_y_down", "printed_x_down_y_right", "printed_x_right_y_up"):
        raise ValueError("fixture Tag axis convention must be explicit")
    h = side / 2
    # Detector order: decoded top-left, top-right, bottom-right, bottom-left.
    local = np.array([[-h, -h], [h, -h], [h, h], [-h, h]])
    if axes == "printed_x_down_y_right":
        local = local[:, [1, 0]]
    if axes == "printed_x_right_y_up":
        local[:, 1] *= -1
    directions = rays(corners, K, D) @ C[:3, :3].T
    if np.any(np.abs(directions[:, 2]) < 0.2):
        raise ValueError("Tag plane nearly edge-on")
    scales = (top_z_mm - C[2, 3]) / directions[:, 2]
    if np.any(scales <= 0):
        raise ValueError("Tag top plane behind camera")
    world = C[:3, 3] + scales[:, None] * directions
    centre = world[:, :2].mean(0)
    U, _, Vt = np.linalg.svd((world[:, :2] - centre).T @ local)
    basis = U @ Vt
    # Printed +Y points down, hence a visible horizontal marker has +Z into
    # the fixture (world -Z). Do not silently flip a decoded marker axis.
    normal = -1.0 if axes == "printed_x_right_y_down" else 1.0
    if np.linalg.det(basis) * normal < 0:
        raise ValueError("Tag normal/plane convention inconsistent")
    T = np.eye(4)
    T[:2, :2] = basis
    T[2, 2] = normal
    T[:3, 3] = [*centre, top_z_mm]
    fixture = T.copy()
    fixture[:3, 3] = T[:3, :3] @ offset + T[:3, 3]
    model_world = np.c_[local @ basis.T + centre, np.full(4, top_z_mm)]
    fitted_pixels = project(model_world, K, D, C)
    residual = np.linalg.norm(world - model_world, axis=1)
    reprojection = np.linalg.norm(corners - fitted_pixels, axis=1)
    pixel_edges = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    world_edges = np.linalg.norm(np.roll(world, -1, axis=0) - world, axis=1)
    quality = dict(
        min_edge_px=float(pixel_edges.min()),
        measured_edge_mm=world_edges.tolist(),
        max_edge_size_error_ratio=float(np.max(np.abs(world_edges - side)) / side),
        plane_fit_rms_mm=float(np.sqrt(np.mean(residual**2))),
        reprojection_rms_px=float(np.sqrt(np.mean(reprojection**2))),
    )
    checks = dict(
        min_edge_px=quality["min_edge_px"] >= settings.get("min_edge_px", 16.0),
        edge_size=quality["max_edge_size_error_ratio"]
        <= settings.get("max_edge_size_error_ratio", 0.2),
        plane_fit=quality["plane_fit_rms_mm"] <= settings.get("max_plane_fit_rms_mm", 2.0),
        reprojection=quality["reprojection_rms_px"] <= settings.get("max_reprojection_rms_px", 1.5),
    )
    quality.update(checks=checks, passed=all(checks.values()))
    yaw = float(np.degrees(np.arctan2(fixture[1, 0], fixture[0, 0])))
    return dict(
        method="aruco_known_top_plane_rigid_fit",
        marker_id=int(settings["marker_id"]),
        marker_size_mm=side,
        dictionary=settings["dictionary"],
        frame_id=settings.get("base_frame", "base_link"),
        units="mm",
        axes=axes,
        axis_definition=(
            "decoded printed marker +X down, +Y right, +Z out of top; fixture axes aligned"
            if axes == "printed_x_down_y_right"
            else (
                "decoded printed marker +X right, +Y up, +Z out of top; fixture axes aligned"
                if axes == "printed_x_right_y_up"
                else "decoded printed marker +X right, +Y down, +Z into top; fixture axes aligned"
            )
        ),
        T_base_tag=T.tolist(),
        T_base_fixture=fixture.tolist(),
        tag_center_base_mm=T[:3, 3].tolist(),
        surface_center_mm=fixture[:3, 3].tolist(),
        fixture_center_in_tag_mm=offset.tolist(),
        yaw_base_deg=yaw,
        marker_corners_px=corners.tolist(),
        pixel_center=project([fixture[:3, 3]], K, D, C)[0].tolist(),
        top_z_mm=float(top_z_mm),
        quality=quality,
        orientation_model="horizontal fixture top; roll/pitch constrained, not measured",
        screw_ready=False,
        validation_note="Repeatability and reprojection do not certify screw-hole/TCP absolute accuracy.",
    )


def detect_fixture(image, K, D, C, settings, top_z_mm):
    dictionary = settings.get("dictionary", "DICT_4X4_50")
    if dictionary != "DICT_4X4_50":
        raise ValueError("unsupported configured Tag dictionary")
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize = 3
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary)), params
    )
    corners, ids, _ = detector.detectMarkers(image)
    wanted = (
        []
        if ids is None
        else [c for c, i in zip(corners, ids.ravel()) if i == settings["marker_id"]]
    )
    if len(wanted) != 1:
        raise ValueError(f"need exactly one Tag {settings['marker_id']}, found {len(wanted)}")
    return from_corners(wanted[0], K, D, C, settings, top_z_mm)
