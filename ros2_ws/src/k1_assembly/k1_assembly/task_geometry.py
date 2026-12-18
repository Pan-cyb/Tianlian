"""Workpiece-independent pick/place and unload transforms, in world millimetres."""

import math
import numpy as np

UNLOAD_BODY_POSITION_TOLERANCE_MM = 50.0


def grasp_xy(observation, profile, keypoint="grasp"):
    """Move only the camera-derived TCP contact toward the detected wide label."""
    points = observation.get("keypoints_base_mm", {})
    raw = np.asarray(points.get(keypoint, observation["position_base_mm"]), float)
    offset = profile["pick_place"].get("grasp_offset_toward_wide_mm", 0.0)
    if (keypoint != "grasp" or offset == 0 or
            observation.get("localization_method") == "verified_robot_placement"):
        return raw[:2].copy()
    if "grasp" not in points or "wide" not in points:
        raise ValueError("grasp offset requires detected grasp and wide keypoints")
    point = np.asarray(points["grasp"], float)
    wide = np.asarray(points["wide"], float)
    if point.shape != (3,) or wide.shape != (3,) or not np.isfinite([point, wide]).all():
        raise ValueError("grasp offset requires finite 3D grasp and wide keypoints")
    direction = wide[:2] - point[:2]
    length = np.linalg.norm(direction)
    if length <= 1e-6:
        raise ValueError("grasp and wide overlap; grasp offset direction is undefined")
    return point[:2] + direction / length * offset


def tip_pose(xy, z, yaw_deg):
    angle = math.radians(yaw_deg)
    x = np.array([math.cos(angle), math.sin(angle), 0.0])
    down = np.array([0.0, 0.0, -1.0])
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack([x, np.cross(down, x), down])
    pose[:3, 3] = [*xy, z]
    return pose


def part_body(observation, profile, table_z):
    axis = math.radians(observation["yaw_base_deg"])
    y = np.array([math.cos(axis), math.sin(axis), 0.0])
    up = np.array([0.0, 0.0, 1.0])
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack([np.cross(y, up), y, up])
    pose[:3, 3] = [
        *observation["position_base_mm"][:2],
        table_z + profile["part"]["size_mm"][2] / 2,
    ]
    pose[:2, 3] += (
        pose[:3, :3] @ np.array([*profile["part"]["body_center_from_grasp_xy_mm"], 0.0])
    )[:2]
    return pose


def nominal_placed_body(fixture, profile, table_z):
    """Configured seated-part pose, also used for explicitly confirmed manual loading."""
    pick = profile["pick_place"]
    wide = math.radians(pick["wide_end_world_yaw_deg"])
    y = profile["part"]["physical_wide_axis_sign"] * np.array([math.cos(wide), math.sin(wide), 0.0])
    up = np.array([0.0, 0.0, 1.0])
    body = np.eye(4)
    body[:3, :3] = np.column_stack([np.cross(y, up), y, up])
    xy = np.array(fixture["position_base_mm"][:2]) + pick["placement_offset_world_xy_mm"]
    body[:3, 3] = [
        *xy,
        table_z
        + profile["part"]["size_mm"][2] / 2
        + pick["release_height_mm"]
        - pick["grasp_height_mm"],
    ]
    return body


def release_pose(fixture, local_body, profile, table_z):
    pick = profile["pick_place"]
    body = nominal_placed_body(fixture, profile, table_z)
    target = body @ np.linalg.inv(local_body)
    if abs(target[2, 3] - table_z - pick["release_height_mm"]) > 2:
        raise ValueError("measured grip transform conflicts with configured release height")
    target[2, 3] = table_z + pick["release_height_mm"]
    return target


def return_waypoints(current, home):
    """Signed physical joints: no modulo wrapping of bounded axes."""
    delta = {name: home[name] - current[name] for name in home}
    if max(abs(v) for v in delta.values()) > math.radians(270):
        raise ValueError("home requires more than 270 degrees on a joint")
    if sum(abs(v) > math.pi for v in delta.values()) > 1:
        raise ValueError("home requires multiple large joint unwinds")
    count = max(1, math.ceil(max(abs(v) for v in delta.values()) / math.radians(135)))
    return [
        {name: current[name] + delta[name] * i / count for name in home}
        for i in range(1, count + 1)
    ]


def unload_poses(fixture, body, profile, table_z):
    """Use a verified placed body; output offsets are explicitly in world XY."""
    settings = profile["unload"]
    fixture_xy = np.asarray(fixture["position_base_mm"][:2], float)
    xy = fixture_xy + settings["pickup_offset_world_xy_mm"]
    expected_body_xy = fixture_xy + profile["pick_place"]["placement_offset_world_xy_mm"]
    if np.linalg.norm(expected_body_xy - body[:2, 3]) > UNLOAD_BODY_POSITION_TOLERANCE_MM:
        raise ValueError(f"fixture/placed body mismatch exceeds {UNLOAD_BODY_POSITION_TOLERANCE_MM:g} mm; do not unload a moved fixture")
    yaw = np.degrees(np.arctan2(body[1, 1], body[0, 1])) + 90
    pickup = tip_pose(xy, table_z + settings["pickup_height_mm"], yaw)
    hover = pickup.copy()
    lift = pickup.copy()
    if "hover_tip_z_mm" in settings:
        hover[2, 3] = lift[2, 3] = settings["hover_tip_z_mm"]
    else:
        hover[2, 3] += settings["approach_clearance_mm"]
        lift[2, 3] += settings["lift_mm"]
    transfer = lift.copy()
    if "output_offset_world_xy_mm" in settings:
        transfer[:2, 3] = fixture_xy + settings["output_offset_world_xy_mm"]
    else:
        transfer[:2, 3] += settings["translate_world_xy_mm"]
    release = transfer.copy()
    release[2, 3] = table_z + settings["release_height_mm"]
    retreat = release.copy()
    if "hover_tip_z_mm" in settings:
        retreat[2, 3] = settings["hover_tip_z_mm"]
    else:
        retreat[2, 3] += settings["retreat_mm"]
    bottom = release[2, 3] - pickup[2, 3] + body[2, 3] - profile["part"]["size_mm"][2] / 2
    # Independently calibrated release height may leave a gap above the table.
    # Keep actual payload penetration protection with endpoint feedback tolerance.
    if bottom < table_z - 0.2:
        raise ValueError(
            f"unload release payload bottom {bottom - table_z:.3f} mm above table "
            "is outside the table support tolerance (minimum -0.2 mm)"
        )
    return dict(
        unload_approach=hover, unload_grasp=pickup, unload_lift=lift,
        unload_transfer=transfer, unload_release=release, unload_retreat=retreat,
    )
