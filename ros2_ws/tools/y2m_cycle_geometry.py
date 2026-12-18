"""Candidate full-cycle wrist geometry; simulation strokes are not fastening."""

from copy import deepcopy
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


def arm_joints(arm):
    if arm not in ("left", "right"):
        raise ValueError("Expected left or right arm")
    return [f"{arm}_tl_robot_joint{i}" for i in range(1, 8)]


def make_fk(model_path, arm):
    root = ET.parse(model_path).getroot()
    by_child = {j.find("child").get("link"): j for j in root.findall("joint")}
    chain, link = [], f"{arm}_tl_robot_link7"
    while link != "base_link":
        joint = by_child[link]
        origin = joint.find("origin")
        transform = np.eye(4)
        if origin is not None:
            transform[:3, :3] = Rotation.from_euler(
                "xyz", list(map(float, origin.get("rpy", "0 0 0").split()))).as_matrix()
            transform[:3, 3] = list(map(float, origin.get("xyz", "0 0 0").split()))
        axis = joint.find("axis")
        chain.append((joint, transform, np.array(list(map(
            float, axis.get("xyz", "1 0 0").split()))) if axis is not None else np.zeros(3)))
        link = joint.find("parent").get("link")
    chain.reverse()

    def fk(state):
        js = state["joint_state"]
        values = dict(zip(js["name"], js["position"]))
        result = np.eye(4)
        for joint, origin, axis in chain:
            motion = np.eye(4)
            value = values.get(joint.get("name"), 0.)
            if joint.get("type") in ("revolute", "continuous"):
                motion[:3, :3] = Rotation.from_rotvec(axis*value).as_matrix()
            elif joint.get("type") == "prismatic":
                motion[:3, 3] = axis*value
            result = result @ origin @ motion
        return result
    return fk


def pose_record(matrix):
    return dict(position_m=matrix[:3, 3].tolist(),
                quaternion_xyzw=Rotation.from_matrix(matrix[:3, :3]).as_quat().tolist())


def pose_matrix(record):
    xyz = np.asarray(record["position_m"], float)
    q = np.asarray(record["quaternion_xyzw"], float)
    if xyz.shape != (3,) or q.shape != (4,) or not np.isfinite(np.r_[xyz, q]).all():
        raise ValueError("Invalid finite wrist pose")
    if abs(np.linalg.norm(q)-1.) > 1e-4:
        raise ValueError("Quaternion is not normalized")
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(q).as_matrix()
    result[:3, 3] = xyz
    return result


def shifted(matrix, delta):
    result = matrix.copy()
    result[:3, 3] += np.asarray(delta, float)
    return result


def mirror_pose(matrix):
    reflection = np.diag([1., -1., 1.])
    result = matrix.copy()
    result[:3, 3] = reflection @ matrix[:3, 3]
    result[:3, :3] = reflection @ matrix[:3, :3] @ reflection
    return result


def modeled_tool_reference_z(loading_config, state, root):
    wrist = make_fk(Path(root) / loading_config["model"], "right")(state)
    offset = np.asarray(json.loads(
        (Path(root) / loading_config["tip_model"]).read_text()
    )["modeled_fingertip_midpoint_in_wrist_m"], float)
    height = float((wrist[:3, 3]+wrist[:3, :3] @ offset)[2])
    if not math.isfinite(height):
        raise ValueError("First-pick tool reference height must be finite")
    return height


def validate_cycle_config(config):
    if "business_points" in config:
        if config.get("output_height_source", "configured") not in (
                "configured", "first_pick_tool_reference"):
            raise ValueError("Unknown output height source")
        keys = ("fixture_clearance_m", "home_rise_m", "left_sim_descent_m",
                "velocity_scale", "acceleration_scale")
        values = {key: float(config[key]) for key in keys}
        if not all(map(math.isfinite, values.values())):
            raise ValueError("Full-cycle settings must be finite")
        if not 0 < values["left_sim_descent_m"] < values["fixture_clearance_m"]:
            raise ValueError("Simulation descent must stop above the fixture reference")
        if not (0 < values["home_rise_m"] <= .12 and
                0 < values["fixture_clearance_m"] <= .2):
            raise ValueError("Invalid candidate offsets")
        if not all(0 < values[k] <= 1 for k in ("velocity_scale", "acceleration_scale")):
            raise ValueError("Cycle velocity/acceleration scales must be in (0,1]")
        points = config["business_points"]
        required = {"right_home", "left_home", "fixture_place", "fastening",
                    "fixture_pick", "output_place", "first_pick"}
        if set(points) != required or points["first_pick"] != {"source": "yolo_once"}:
            raise ValueError("Expected seven named business points, with first_pick from YOLO")
        for name in required - {"first_pick"}:
            pose_matrix(points[name])
        return
    keys = ("fixture_clearance_m", "home_rise_m", "left_sim_descent_m",
            "output_right_m", "output_height_offset_m", "left_sim_yaw_deg",
            "velocity_scale", "acceleration_scale")
    values = {key: float(config[key]) for key in keys}
    for key in ("output_forward_m", "unload_forward_m", "home_right_shift_m",
                "left_home_extra_right_m"):
        values[key] = float(config.get(key, 0.))
    if not all(map(math.isfinite, values.values())):
        raise ValueError("Full-cycle settings must be finite")
    if not 0 < values["left_sim_descent_m"] < values["fixture_clearance_m"]:
        raise ValueError("Simulation descent must stop above the fixture reference")
    if not (0 < values["home_rise_m"] <= .12 and
            0 < values["output_right_m"] <= .2 and
            0 < values["fixture_clearance_m"] <= .2):
        raise ValueError("Invalid candidate offsets")
    if not (0 < values["velocity_scale"] <= 1 and
            0 < values["acceleration_scale"] <= 1):
        raise ValueError("Cycle velocity/acceleration scales must be in (0,1]")
    allowed = {"right_fixture", "right_fixture_above", "right_home", "left_home",
               "left_fixture_above", "left_sim_low", "right_output", "right_output_above"}
    for name, record in config.get("pose_overrides", {}).items():
        if name not in allowed:
            raise ValueError(f"Unknown pose override: {name}")
        pose_matrix(record)


def candidate_targets(loading_config, cycle_config, body_state, root, *,
                      first_pick_tool_z_m=None):
    validate_cycle_config(cycle_config)
    if "business_points" in cycle_config:
        points = cycle_config["business_points"]
        records = {name: pose_matrix(record) for name, record in points.items()
                   if name != "first_pick"}
        if cycle_config.get("output_height_source") == "first_pick_tool_reference":
            height = float(loading_config["plane_z_m"] if first_pick_tool_z_m is None
                           else first_pick_tool_z_m)
            if not math.isfinite(height):
                raise ValueError("First-pick tool reference height must be finite")
            offset = np.asarray(json.loads(
                (Path(root) / loading_config["tip_model"]).read_text()
            )["modeled_fingertip_midpoint_in_wrist_m"], float)
            records["output_place"][2, 3] = height-(
                records["output_place"][:3, :3] @ offset)[2]
        for name in ("fixture_place", "fixture_pick", "output_place"):
            records[name+"_above"] = shifted(
                records[name], [0., 0., float(cycle_config["fixture_clearance_m"])])
        records["fastening_above"] = shifted(
            records["fastening"], [0., 0., float(cycle_config["left_sim_descent_m"])])
        return {name: pose_record(matrix) for name, matrix in records.items()}
    model_path = Path(root) / loading_config["model"]
    reference = json.loads(
        (Path(root) / loading_config["fixture_reference"]).read_text())
    seated_state = deepcopy(body_state)
    original = reference["joint_state"]
    mapping = dict(zip(original["names"], original["positions_rad"]))
    js = seated_state["joint_state"]
    js["position"] = [mapping.get(n, q) for n, q in zip(js["name"], js["position"])]
    seat = make_fk(model_path, "right")(seated_state)
    seat = shifted(seat, loading_config["fixture_offset_base_m"])
    clearance = float(cycle_config["fixture_clearance_m"])
    home_rise = float(cycle_config["home_rise_m"])
    descend = float(cycle_config["left_sim_descent_m"])
    output_right = float(cycle_config["output_right_m"])
    home = shifted(seat, [0., -.1, home_rise])
    left_home = mirror_pose(home)
    home_shift = [0., -float(cycle_config.get("home_right_shift_m", 0.)), 0.]
    home = shifted(home, home_shift)
    left_home = shifted(left_home, home_shift)
    left_home = shifted(
        left_home, [0., -float(cycle_config.get("left_home_extra_right_m", 0.)), 0.])
    # No screwdriver TCP is available. Use a wrist pose with the fingers
    # mirrored, so this is a motion demonstration, not a hole-contact target.
    tip_offset = np.asarray(json.loads(
        (Path(root) / loading_config["tip_model"]).read_text()
    )["modeled_fingertip_midpoint_in_wrist_m"], float)
    left_above = shifted(seat, [0., 0., clearance])
    left_above[:3, :3] = (Rotation.from_euler(
        "z", float(cycle_config["left_sim_yaw_deg"]), degrees=True).as_matrix()
        @ left_home[:3, :3])
    common_tip = seat[:3, 3]+seat[:3, :3] @ tip_offset+[0., 0., clearance]
    left_above[:3, 3] = common_tip-left_above[:3, :3] @ tip_offset
    left_low = shifted(left_above, [0., 0., -descend])
    output = shifted(seat, [float(cycle_config.get("output_forward_m", 0.)),
                            -output_right, cycle_config["output_height_offset_m"]])
    unload = shifted(seat, [float(cycle_config.get("unload_forward_m", 0.)), 0., 0.])
    records = {
        "right_fixture": unload, "right_fixture_above": shifted(unload, [0., 0., clearance]),
        "right_home": home, "left_home": left_home,
        "left_fixture_above": left_above, "left_sim_low": left_low,
        "right_output": output, "right_output_above": shifted(output, [0., 0., clearance]),
    }
    result = {name: pose_record(matrix) for name, matrix in records.items()}
    for name, override in cycle_config.get("pose_overrides", {}).items():
        if name not in result:
            raise ValueError(f"Unknown pose override: {name}")
        result[name] = pose_record(pose_matrix(override))
    return result


def tail_steps(targets, *, homes_ready=False):
    """Strict single-arm sequence; the other arm remains parked."""
    def motion(name, arm, target, cartesian=False):
        return dict(name=name, kind="motion", arm=arm, target=targets[target],
                    cartesian=cartesian, orientation_free=arm == "left")
    explicit = "fixture_pick" in targets
    pick = "fixture_pick" if explicit else "right_fixture"
    work = "fastening" if explicit else "left_sim_low"
    work_above = "fastening_above" if explicit else "left_fixture_above"
    output = "output_place" if explicit else "right_output"
    setup = [] if homes_ready else [
        motion("right_park", "right", "right_home"),
        motion("left_home", "left", "left_home"),
    ]
    return setup + [
        motion("left_above", "left", work_above),
        motion("left_descend", "left", work, True),
        motion("left_rise", "left", work_above, True),
        motion("left_return", "left", "left_home"),
        motion("unload_above", "right", pick+"_above"),
        motion("unload_descend", "right", pick, True),
        dict(name="unload_close", kind="close"),
        motion("unload_lift", "right", pick+"_above", True),
        motion("output_above", "right", output+"_above", True),
        motion("output_descend", "right", output, True),
        dict(name="output_release", kind="release"),
        motion("output_rise", "right", output+"_above", True),
        motion("right_return", "right", "right_home"),
    ]
