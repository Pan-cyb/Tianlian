"""Table-supported intermediate placement and multiple labelled TCP candidates (mm)."""

import copy
import numpy as np
from .task_geometry import grasp_xy
from scipy.spatial.transform import Rotation

from .task_geometry import part_body, tip_pose, nominal_placed_body


def collision_envelope(part, profile, table_z):
    """Enlarge, never shrink, the nominal box to cover all measured label positions."""
    body = part_body(part, profile, table_z)
    points = part.get("keypoints_base_mm", {})
    if not all(name in points for name in profile["regrasp"]["keypoints"]):
        raise ValueError("fresh grasp/narrow/wide world keypoints required; restart camera service")
    size = np.asarray(profile["part"]["size_mm"], float)
    lo, hi = -size / 2, size / 2
    for name in profile["regrasp"]["keypoints"]:
        p = np.asarray(points[name], float)
        if p.shape != (3,) or not np.isfinite(p).all():
            raise ValueError("invalid world grasp keypoint")
        local = (np.linalg.inv(body) @ np.r_[p[:2], body[2, 3], 1.0])[:2]
        if np.linalg.norm(local) > max(size[:2]) * 1.25:
            raise ValueError("label geometry is inconsistent with configured workpiece dimensions")
        lo[:2] = np.minimum(lo[:2], local - 2)
        hi[:2] = np.maximum(hi[:2], local + 2)
    offset = np.eye(4)
    offset[:3, 3] = (lo + hi) / 2
    return dict(offset=offset.tolist(), size_mm=(hi-lo).tolist())


def candidates(part, profile, table_z):
    settings = profile["regrasp"]
    body = part_body(part, profile, table_z)
    collision_envelope(part, profile, table_z)
    points = part.get("keypoints_base_mm", {})
    if not all(name in points for name in settings["keypoints"]):
        raise ValueError("fresh grasp/narrow/wide world keypoints required; restart camera service")
    # Prefer small tilts, but evaluate every approved contact point before increasing tilt.
    for angle in settings["tilt_angles_deg"]:
        axes = ["x"] if angle == 0 else settings["tilt_axes"]
        for name in settings["keypoints"]:
            p = np.asarray(points[name], float)
            if p.shape != (3,) or not np.isfinite(p).all():
                raise ValueError("invalid world grasp keypoint")
            for yaw in [part["yaw_base_deg"] + 90, part["yaw_base_deg"] + 270]:
                for axis in axes:
                    heights = settings.get("grasp_heights_by_keypoint_mm", {}).get(
                        name, settings.get("grasp_heights_mm", []),
                    )
                    for height in heights:
                        grasp = tip_pose(grasp_xy(part, profile, name), table_z + height, yaw)
                        grasp[:3, :3] = grasp[:3, :3] @ Rotation.from_euler(
                            axis, angle, degrees=True,
                        ).as_matrix()
                        outward = -grasp[:3, 2]
                        approach = grasp.copy()
                        clearance = profile["pick_place"]["hover_tip_z_mm"] - grasp[2, 3]
                        limit = settings.get("approach_distance_limit_mm", 150.0)
                        # At 90 degrees the tool approaches horizontally. Near 90,
                        # intersecting the hover plane would create huge offsets.
                        distance = limit if outward[2] <= 1e-6 else min(clearance / outward[2], limit)
                        approach[:3, 3] += outward * distance
                        lift = grasp.copy()
                        lift[2, 3] = profile["pick_place"]["hover_tip_z_mm"]
                        yield dict(keypoint=name, tilt_deg=angle, tilt_axis=axis, yaw_deg=yaw,
                                   grasp_height_mm=height, grasp=grasp, approach=approach, lift=lift,
                                   local_body=np.linalg.inv(grasp) @ body)


def staging_body(fixture, profile, table_z, clearance=True):
    settings = profile["regrasp"]
    yaw = np.radians(settings["staging_yaw_world_deg"])
    y = profile["part"]["physical_wide_axis_sign"] * np.array([np.cos(yaw), np.sin(yaw), 0.0])
    up = np.array([0.0, 0.0, 1.0])
    body = np.eye(4)
    body[:3, :3] = np.column_stack([np.cross(y, up), y, up])
    body[:2, 3] = (np.asarray(fixture["position_base_mm"][:2])
                   + settings["staging_offset_world_xy_mm"])
    body[2, 3] = table_z + profile["part"]["size_mm"][2] / 2
    if clearance:
        body[2, 3] += settings["release_clearance_mm"]
    return body


def relay_targets(candidate, fixture, profile, table_z):
    body = staging_body(fixture, profile, table_z)
    release = body @ np.linalg.inv(candidate["local_body"])
    hover = release.copy()
    hover[2, 3] = max(profile["pick_place"]["hover_tip_z_mm"],
                      release[2, 3] + profile["regrasp"]["retreat_mm"])
    return dict(staging_body=body, relay_hover=hover, relay_release=release)


def direct_fixture_targets(local_body, fixture, profile, table_z):
    """Keep the configured seated body pose even when its TCP grip is tilted."""
    body = nominal_placed_body(fixture, profile, table_z)
    release = body @ np.linalg.inv(local_body)
    hover = release.copy()
    hover[2, 3] = max(profile["pick_place"]["hover_tip_z_mm"],
                      release[2, 3] + profile["regrasp"]["retreat_mm"])
    # TCP release Z is derived from the full grip transform; never clamp it to a
    # vertical-grip height, which would shift the part in the fixture.
    return dict(fixture_body=body, direct_hover=hover, direct_release=release)


def staged_observation(fixture, profile, table_z):
    body = staging_body(fixture, profile, table_z, clearance=False)
    grasp = body[:3, 3] - body[:3, :3] @ np.r_[
        profile["part"]["body_center_from_grasp_xy_mm"], 0.0,
    ]
    axis = body[:3, 1]
    grasp[2] = table_z + profile["part"]["observation_height_mm"]
    return dict(position_base_mm=grasp.tolist(),
                yaw_base_deg=float(np.degrees(np.arctan2(axis[1], axis[0]))),
                localization_method="verified_robot_placement",
                reference_definition="known staging placement, original grasp label")


def second_grasp_profile(profile):
    """Use a measured second grip height while preserving the seated part's body pose."""
    result = copy.deepcopy(profile)
    pick = result["pick_place"]
    height = result["regrasp"].get("second_grasp_height_mm", pick["grasp_height_mm"])
    pick["release_height_mm"] += height - pick["grasp_height_mm"]
    pick["grasp_height_mm"] = height
    return result


def verify_staged_observation(part, fixture, profile, table_z):
    body = part_body(part, profile, table_z)
    expected = staging_body(fixture, profile, table_z, clearance=False)
    if np.linalg.norm(body[:2, 3] - expected[:2, 3]) > 10:
        raise ValueError("observed workpiece is not within 10mm of the staging point")
    angle = np.degrees(Rotation.from_matrix(expected[:3, :3].T @ body[:3, :3]).magnitude())
    if angle > 5:
        raise ValueError("staged workpiece yaw differs by more than 5deg; regrasp stopped")
    return body
