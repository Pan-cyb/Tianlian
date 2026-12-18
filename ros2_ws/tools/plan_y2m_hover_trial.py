"""Plan a modeled fingertip hover trial; never sends execution goals."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.spatial.transform import Slerp
from y2m_planning_scene import read_planning_scene
from y2m_cartesian_request import request_cartesian_path
from y2m_path_validation import validate_path_states
from y2m_cycle_geometry import pose_matrix
from y2m_body_tolerances import nonmoving_joint_tolerance


RETURN_RISE_M = .080


def horizontal_wrist_rotation(rotation):
    forward = np.array([rotation[0, 2], rotation[1, 2], 0.])
    if np.linalg.norm(forward) < .5:
        raise ValueError("Finger forward direction is too vertical for this leveling operation")
    forward /= np.linalg.norm(forward)
    normal = np.array([0., 0., -1. if rotation[2, 0] < 0 else 1.])
    across = np.cross(forward, normal)
    return np.column_stack((normal, across, forward))


def model_joint_bounds(limits, names):
    """Use model limits without an extra radius around the current state."""
    return (np.array([float(limits[k].get("lower")) for k in names]),
            np.array([float(limits[k].get("upper")) for k in names]))


def checked_ik_joints(joint_names, positions, expected, lower, upper):
    if len(joint_names) != len(positions) or len(set(joint_names)) != len(joint_names):
        raise ValueError("Malformed native IK joint state")
    values = dict(zip(joint_names, positions))
    if any(name not in values for name in expected):
        raise ValueError("Native IK omitted right-arm joints")
    q = np.array([values[name] for name in expected], dtype=float)
    if not np.isfinite(q).all() or np.any(q < lower) or np.any(q > upper):
        raise ValueError("Native IK solution violates model joint limits")
    return q


def fixture_stage_position(seated_xyz, stage, clearance, offset_base=(0., 0., 0.),
                           start_xyz=None):
    position = np.asarray(seated_xyz, float) + np.asarray(offset_base, float)
    if position.shape != (3,) or not np.isfinite(position).all():
        raise ValueError("Fixture offset must be a finite base-frame XYZ vector")
    if stage == "above":
        position[2] += clearance
    elif stage == "right":
        position[1] -= .100
    elif stage in ("return_lift", "return_right"):
        start = np.asarray(start_xyz, float)
        if start.shape != (3,) or not np.isfinite(start).all():
            raise ValueError("Return stage requires a finite initial wrist position")
        if stage == "return_lift":
            position = start + [0., 0., RETURN_RISE_M]
        else:
            position[1] -= .100
            position[2] = start[2]
    elif stage != "seated":
        raise ValueError(f"Unknown fixture stage: {stage}")
    return position


def configured_fixture_target(seated, stage, clearance, offset, initial, points=None):
    if not points:
        position = fixture_stage_position(
            seated[:3, 3], stage, clearance, offset, initial[:3, 3])
        rotation = initial[:3, :3] if stage.startswith("return_") else seated[:3, :3]
        return position, rotation
    fixture, home = map(pose_matrix, (points["fixture_place"], points["right_home"]))
    if stage == "right":
        return home[:3, 3], home[:3, :3]
    if stage == "return_right":
        if abs(initial[2, 3]-home[2, 3]) > .002:
            raise ValueError("Raised return height must match the configured right home")
        return home[:3, 3], home[:3, :3]
    if stage == "return_lift":
        if home[2, 3] < initial[2, 3]+RETURN_RISE_M-.002:
            raise ValueError("Configured right home must permit the 80mm release retreat")
        return initial[:3, 3]+[0., 0., home[2, 3]-initial[2, 3]], initial[:3, :3]
    return (fixture[:3, 3]+[0., 0., clearance if stage == "above" else 0.],
            fixture[:3, :3])


def preplanning_scene(source, read_live):
    if source is None:
        return read_live()
    from moveit_msgs.msg import PlanningScene
    from rosidl_runtime_py.set_message import set_message_fields
    scene = PlanningScene()
    set_message_fields(scene, json.loads(Path(source).read_text()))
    return scene


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--target", type=Path)
    parser.add_argument("--level-current-tip", action="store_true")
    parser.add_argument("--tip-z-step-m", type=float,
                        help="Fixed-orientation vertical step; at most 0.12 m")
    parser.add_argument("--fixture-stage",
                        choices=("above", "seated", "right", "return_lift", "return_right"),
                        help="right: 100 mm toward robot-right (-base Y), same seated height")
    parser.add_argument("--fixture-reference", type=Path)
    parser.add_argument("--cycle-config", type=Path,
                        help="Loading snapshot containing explicit cycle_points")
    parser.add_argument("--fixture-clearance-m", type=float, default=.100)
    parser.add_argument("--fixture-offset-base-m", type=float, nargs=3, default=(0., 0., 0.))
    parser.add_argument("--tip-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-state", type=Path,
                        help="Predicted preceding endpoint for preplanning only")
    parser.add_argument("--planning-scene", type=Path,
                        help="Reuse a scene within the same cycle's preplanning chain")
    parser.add_argument("--planning-attempts", type=int, default=5)
    parser.add_argument("--planning-time-s", type=float, default=30.)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Output already exists")
    if args.planning_scene and args.start_state is None:
        parser.error("A reused planning scene requires a predicted start state")
    if (args.planning_attempts < 1 or not np.isfinite(args.planning_time_s)
            or args.planning_time_s <= 0):
        parser.error("Planning attempts/time must be positive")
    if sum((args.target is not None, args.level_current_tip,
            args.tip_z_step_m is not None, args.fixture_stage is not None)) != 1:
        parser.error("Choose one hover, leveling, vertical or fixture operation")
    if args.fixture_stage and (args.fixture_reference is None
                              or not .060 <= args.fixture_clearance_m <= .120):
        parser.error("Fixture operation needs a reference and clearance of 60 to 120 mm")
    if args.tip_z_step_m is not None and (
            not np.isfinite(args.tip_z_step_m) or abs(args.tip_z_step_m) > .12
            or abs(args.tip_z_step_m) < .001):
        parser.error("Vertical step must be finite, 1 to 120 mm")

    import rclpy
    from moveit_msgs.msg import (
        Constraints, JointConstraint, MotionPlanRequest, PlanningSceneComponents,
    )
    from moveit_msgs.srv import (
        GetMotionPlan, GetPlanningScene, GetStateValidity, GetCartesianPath, GetPositionIK,
    )
    from geometry_msgs.msg import Pose
    from rcl_interfaces.msg import Log
    from rosidl_runtime_py.convert import message_to_ordereddict
    from plan_y2m_right_boundary import GROUP, JOINTS, boundary, fk

    tree = ET.parse(args.model).getroot()
    bychild = {j.find("child").get("link"): j for j in tree.findall("joint")}
    chain, link = [], "right_tl_robot_link7"
    while link != "base_link":
        joint = bychild[link]
        origin = joint.find("origin")
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_euler(
            "xyz", [float(x) for x in origin.get("rpy", "0 0 0").split()],
        ).as_matrix()
        transform[:3, 3] = [float(x) for x in origin.get("xyz", "0 0 0").split()]
        axis = np.array([float(x) for x in joint.find("axis").get("xyz").split()])
        chain.append((joint, transform, axis))
        link = joint.find("parent").get("link")
    chain.reverse()
    limits = {j.get("name"): j.find("limit") for j in tree.findall("joint")
              if j.find("limit") is not None}
    offset = np.array(json.loads(args.tip_model.read_text())["modeled_fingertip_midpoint_in_wrist_m"])
    target_data = json.loads(args.target.read_text()) if args.target else {}
    target = np.array(target_data["hover_reference_m"]) if args.target else None
    hover_orientation = target_data.get("hover_orientation_xyzw")
    if hover_orientation is not None:
        q = np.asarray(hover_orientation, float)
        if q.shape != (4,) or not np.isfinite(q).all() or abs(np.linalg.norm(q)-1.) > .001:
            parser.error("Invalid hover orientation")
    args.output.mkdir(parents=True)
    report = dict(execution_requested=False,
                  target_tip_m=target.tolist() if target is not None else None,
                  operation=("level_current_tip" if args.level_current_tip else
                             "vertical_tip_step" if args.tip_z_step_m is not None else
                             f"fixture_{args.fixture_stage}" if args.fixture_stage else "hover"),
                  offset_m=offset.tolist(),
                  offset_status="model_reference_not_measured_tcp", logs=[])
    own_ros = not rclpy.ok()
    if own_ros:
        rclpy.init()
    node = rclpy.create_node("y2m_tip_hover_plan_only", enable_rosout=False,
                            start_parameter_services=False)

    def log(message):
        if any(word in message.name for word in ("moveit", "move_group", "ompl")):
            report["logs"].append(dict(name=message.name, level=message.level, text=message.msg))

    node.create_subscription(Log, "/rosout", log, 100)
    clients = {}

    def request(service, name, payload, timeout=10.):
        started = time.monotonic()
        try:
            if name not in clients:
                client = node.create_client(service, name)
                clients[name] = client
                if not client.wait_for_service(timeout_sec=5):
                    raise RuntimeError(f"Unavailable: {name}")
            future = clients[name].call_async(payload)
            rclpy.spin_until_future_complete(node, future, timeout_sec=timeout)
            if not future.done():
                raise RuntimeError(f"No response after {timeout}s: {name}; do not execute")
            return future.result()
        finally:
            finished = time.monotonic()
            report.setdefault("service_events", []).append(
                dict(service=name, event="request_finished",
                     elapsed_s=finished-started, started_monotonic_s=started,
                     finished_monotonic_s=finished))

    try:
        scene = preplanning_scene(
            args.planning_scene, lambda: read_planning_scene(
                node, GetPlanningScene,
                GetPlanningScene.Request(components=PlanningSceneComponents(components=1023)),
                rclpy.spin_until_future_complete,
                record=lambda event: report.setdefault("service_events", []).append(event),
            ).scene)
        report["planning_scene_source"] = (
            str(args.planning_scene) if args.planning_scene else "live")
        with (args.output / "planning_scene.json").open("x") as stream:
            json.dump(message_to_ordereddict(scene), stream)
        if args.start_state:
            predicted = json.loads(args.start_state.read_text())["joint_state"]
            expected = dict(zip(predicted["name"], predicted["position"]))
            live = dict(zip(scene.robot_state.joint_state.name,
                            scene.robot_state.joint_state.position))
            if any(name not in expected or not np.isfinite(expected[name]) for name in JOINTS):
                raise RuntimeError("Predicted start omits finite right-arm joint values")
            for name, value in expected.items():
                if name not in JOINTS and name in live:
                    tolerance = nonmoving_joint_tolerance(name)
                    if abs(live[name]-value) > tolerance:
                        raise RuntimeError(
                            f"Nonmoving joint changed during preplanning: {name}; "
                            f"saved={value:.9f}, live={live[name]:.9f}, "
                            f"delta={abs(live[name]-value):.9f}, tolerance={tolerance:.9f}")
            scene.robot_state.joint_state.position = [
                expected[name] if name in JOINTS else value for name, value in
                zip(scene.robot_state.joint_state.name, scene.robot_state.joint_state.position)]
            scene.robot_state.joint_state.velocity = []
            scene.robot_state.joint_state.effort = []
            report["predicted_start_source"] = str(args.start_state)
        original_start = message_to_ordereddict(scene.robot_state)
        with (args.output / "start_state.json").open("x") as stream:
            json.dump(original_start, stream)
        known = dict(zip(scene.robot_state.joint_state.name, scene.robot_state.joint_state.position))
        q0 = np.array([known[name] for name in JOINTS])

        def model(q):
            values = known | dict(zip(JOINTS, q))
            transform = np.eye(4)
            for joint, origin, axis in chain:
                transform = transform @ origin
                motion = np.eye(4)
                angle = values.get(joint.get("name"), 0)
                if joint.get("type") in ("revolute", "continuous"):
                    motion[:3, :3] = Rotation.from_rotvec(axis * angle).as_matrix()
                elif joint.get("type") == "prismatic":
                    motion[:3, 3] = axis * angle
                transform = transform @ motion
            return transform

        initial = model(q0)
        rotation = initial[:3, :3]
        if args.level_current_tip or args.tip_z_step_m is not None or args.fixture_stage:
            initial_tip = initial[:3, 3] + rotation @ offset
            target = initial_tip.copy()
            if args.tip_z_step_m is not None:
                target[2] += args.tip_z_step_m
            desired = horizontal_wrist_rotation(rotation) if args.level_current_tip else rotation
            if args.fixture_stage:
                reference = json.loads(args.fixture_reference.read_text())
                joints = reference["joint_state"]
                mapping = dict(zip(joints["names"], joints["positions_rad"]))
                seated = model(np.array([mapping[k] for k in JOINTS]))
                recorded = reference["base_link_corroboration"]
                if np.linalg.norm(seated[:3, 3]-recorded["position_m"]) > .002:
                    raise RuntimeError("Current body configuration does not match seated reference")
                points = (json.loads(args.cycle_config.read_text())["cycle_points"]
                          if args.cycle_config else None)
                goal_wrist, desired = configured_fixture_target(
                    seated, args.fixture_stage, args.fixture_clearance_m,
                    args.fixture_offset_base_m, initial, points)
                if args.fixture_stage == "seated":
                    if np.linalg.norm(initial[:2, 3]-goal_wrist[:2]) > .005:
                        raise RuntimeError("Seat descent requires wrist already above fixture")
                    if not .005 < initial[2, 3]-goal_wrist[2] <= .125:
                        raise RuntimeError("Seat descent distance outside operation scope")
                target = goal_wrist + desired @ offset
                report["fixture_reference"] = str(args.fixture_reference)
                report["fixture_offset_base_m"] = list(args.fixture_offset_base_m)
                report["reference_wrist_target_m"] = goal_wrist.tolist()
                report["fixture_clearance_m"] = (args.fixture_clearance_m
                                                 if args.fixture_stage == "above" else 0.)
                report["fixture_right_offset_m"] = .100 if args.fixture_stage == "right" else 0.
                if args.fixture_stage in ("return_lift", "return_right"):
                    report["return_rise_m"] = (
                        RETURN_RISE_M if args.fixture_stage == "return_lift" else 0.)
                    report["fixture_right_offset_m"] = (
                        .100 if args.fixture_stage == "return_right" else 0.)
            angle = Rotation.from_matrix(rotation.T @ desired).magnitude()
            interpolation = Slerp([0., 1.], Rotation.from_matrix(np.array([rotation, desired])))
            waypoints = []
            for fraction in np.linspace(0., 1., 17)[1:]:
                r = interpolation([fraction]).as_matrix()[0]
                tip_at_fraction = initial_tip*(1-fraction) + target*fraction
                position = tip_at_fraction - r @ offset
                p = Pose()
                p.position.x, p.position.y, p.position.z = position
                q = Rotation.from_matrix(r).as_quat()
                p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = q
                waypoints.append(p)
            req = GetCartesianPath.Request(
                start_state=scene.robot_state, group_name=GROUP,
                link_name="right_tl_robot_link7", waypoints=waypoints,
                max_step=.003, revolute_jump_threshold=.08,
                avoid_collisions=True, path_constraints=boundary(),
            )
            req.header.frame_id = "base_link"
            response = request_cartesian_path(
                node, GetCartesianPath, req, rclpy.spin_until_future_complete,
                record=lambda event: report.setdefault("service_events", []).append(event))
            report.update(
                target_tip_m=target.tolist(), fraction=response.fraction,
                orientation_change_deg=float(np.degrees(angle)),
                plan_code=response.error_code.val,
                points=len(response.solution.joint_trajectory.points),
                scene_objects=[o.id for o in scene.world.collision_objects],
                reference_plane="base_link_XY_assumed_parallel_to_table",
            )
            if response.error_code.val != 1 or response.fraction < .99999:
                raise RuntimeError("Incomplete leveling path; no execution")
            tr = response.solution.joint_trajectory
            if tr.joint_names != JOINTS or len(tr.points) < 2:
                raise RuntimeError("Unexpected leveling trajectory")
            if np.max(np.abs(np.array(tr.points[0].positions) - q0)) > .002:
                raise RuntimeError("Leveling trajectory differs from requested start")
            samples = []
            for a, b in zip(tr.points, tr.points[1:]):
                for fraction in np.linspace(0, 1, 5):
                    samples.append(np.array(a.positions)*(1-fraction) + np.array(b.positions)*fraction)
            tip_path = []
            wrist_path = []
            for q in samples:
                pose = model(q)
                tip_path.append(pose[:3, 3] + pose[:3, :3] @ offset)
                wrist_path.append(pose[:3, 3])
            tips = np.array(tip_path)
            if args.level_current_tip:
                maximum_drift = float(np.max(np.linalg.norm(tips-target, axis=1)))
            elif args.fixture_stage:
                line = target-initial_tip
                if np.linalg.norm(line) < 1e-8:
                    maximum_drift = float(np.max(np.linalg.norm(tips-target, axis=1)))
                else:
                    fractions = np.clip(((tips-initial_tip) @ line)/(line @ line), 0, 1)
                    maximum_drift = float(np.max(np.linalg.norm(
                        tips-initial_tip-fractions[:, None]*line, axis=1)))
            else:
                maximum_drift = float(np.max(np.linalg.norm(tips[:, :2]-target[:2], axis=1)))
                if tips[:, 2].min() < min(initial_tip[2], target[2])-.002:
                    raise RuntimeError("Vertical path overshoots requested lower height")
            displacement = float(np.max(np.abs(np.array(samples)-q0)))
            report.update(
                maximum_tip_drift_m=maximum_drift,
                maximum_joint_displacement_deg=float(np.degrees(displacement)),
                tip_path_m=tips.tolist(), wrist_path_m=np.array(wrist_path).tolist(),
                minimum_tip_z_m=float(tips[:, 2].min()),
            )
            if maximum_drift > .002:
                raise RuntimeError("Path exceeds operation tip drift bound")
            validate_path_states(
                node, GetStateValidity, scene.robot_state, JOINTS, samples,
                rclpy.spin_until_future_complete, timeout=10.,
                record=lambda event: report.setdefault("service_events", []).append(event))
            end_pose = model(np.array(tr.points[-1].positions))
            tilt = float(np.degrees(np.arccos(np.clip(abs(end_pose[2, 0]), 0, 1))))
            orientation_error = float(np.degrees(Rotation.from_matrix(
                desired.T @ end_pose[:3, :3]).magnitude()))
            report.update(endpoint_valid=True, endpoint_tilt_deg=tilt,
                          tip_error_m=float(np.linalg.norm(tips[-1]-target)),
                          endpoint_orientation_error_deg=orientation_error)
            if orientation_error > .5 or (not args.fixture_stage and tilt > .5):
                raise RuntimeError("Endpoint is not horizontal")
            with (args.output / "trajectory.json").open("x") as stream:
                json.dump(message_to_ordereddict(response.solution), stream)
            with (args.output / "service_reported_start_state.json").open("x") as stream:
                json.dump(message_to_ordereddict(response.start_state), stream)
            return
        low, high = model_joint_bounds(limits, JOINTS)
        desired_hover = (Rotation.from_quat(hover_orientation).as_matrix()
                         if hover_orientation is not None else rotation)

        def residual(q):
            pose = model(q)
            tip = pose[:3, 3] + pose[:3, :3] @ offset
            return np.r_[tip - target, .005 * (q-q0),
                         (1. if target_data.get("hover_is_horizontal") else
                          .1 if hover_orientation is not None else .01) *
                         Rotation.from_matrix(desired_hover.T @ pose[:3, :3]).as_rotvec()]

        optimum = least_squares(residual, q0, bounds=(low, high), max_nfev=300,
                                ftol=1e-11, xtol=1e-11, gtol=1e-11)
        goal_q = optimum.x
        endpoint = model(goal_q)
        local_tip = endpoint[:3, 3] + endpoint[:3, :3] @ offset
        local_error = float(np.linalg.norm(local_tip-target))
        local_angle = float(np.degrees(Rotation.from_matrix(
            desired_hover.T @ endpoint[:3, :3]).magnitude()))
        orientation_tolerance = .5 if target_data.get("hover_is_horizontal") else 2.
        report["local_ik"] = dict(
            position_error_m=local_error, orientation_error_deg=local_angle,
            active_model_bounds={name: int(active) for name, active in
                                 zip(JOINTS, optimum.active_mask) if active},
        )
        if local_error > .003 or (hover_orientation is not None and
                                 local_angle > orientation_tolerance):
            native = GetPositionIK.Request()
            native.ik_request.group_name = GROUP
            native.ik_request.ik_link_name = "right_tl_robot_link7"
            native.ik_request.robot_state = deepcopy(scene.robot_state)
            native.ik_request.avoid_collisions = True
            native.ik_request.timeout.sec = 2
            native.ik_request.pose_stamped.header.frame_id = "base_link"
            pose = native.ik_request.pose_stamped.pose
            pose.position.x, pose.position.y, pose.position.z = map(
                float, target-desired_hover @ offset)
            quaternion = Rotation.from_matrix(desired_hover).as_quat()
            pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = map(
                float, quaternion)
            result = request(GetPositionIK, "/compute_ik", native)
            report["native_ik_code"] = result.error_code.val
            if result.error_code.val != 1:
                raise RuntimeError(
                    f"Requested position/orientation has no verified IK: native code "
                    f"{result.error_code.val}; local position error {local_error*1000:.2f}mm; "
                    f"model-bound joints {report['local_ik']['active_model_bounds']}")
            js = result.solution.joint_state
            goal_q = checked_ik_joints(js.name, js.position, JOINTS, low, high)
            endpoint = model(goal_q)
        tip = endpoint[:3, 3] + endpoint[:3, :3] @ offset
        report.update(
            tip_error_m=float(np.linalg.norm(tip-target)),
            joint_delta_deg=np.degrees(goal_q-q0).tolist(),
            orientation_change_deg=float(np.degrees(Rotation.from_matrix(
                rotation.T @ endpoint[:3, :3]).magnitude())),
            endpoint_tip_m=tip.tolist(), endpoint_wrist_m=endpoint[:3, 3].tolist(),
            scene_objects=[o.id for o in scene.world.collision_objects],
        )
        if report["tip_error_m"] > .003:
            raise RuntimeError(
                f"IK position error {report['tip_error_m']*1000:.2f}mm exceeds 3mm")
        if hover_orientation is not None:
            error = float(np.degrees(Rotation.from_matrix(
                desired_hover.T @ endpoint[:3, :3]).magnitude()))
            report["hover_orientation_error_deg"] = error
            tolerance = .5 if target_data.get("hover_is_horizontal") else 2.
            if error > tolerance:
                raise RuntimeError(
                    f"Hover orientation error {error:.3f}deg exceeds {tolerance}deg")
            if target_data.get("hover_is_horizontal"):
                tilt = float(np.degrees(np.arccos(np.clip(abs(endpoint[2, 0]), 0., 1.))))
                report["endpoint_tilt_deg"] = tilt
                if tilt > .5:
                    raise RuntimeError("Combined hover/level endpoint is not horizontal")
        state = deepcopy(scene.robot_state)
        state.joint_state.position = [
            float(goal_q[JOINTS.index(k)]) if k in JOINTS else value
            for k, value in zip(state.joint_state.name, state.joint_state.position)
        ]
        valid = request(GetStateValidity, "/check_state_validity",
                        GetStateValidity.Request(robot_state=state, group_name=GROUP))
        report["endpoint_valid"] = valid.valid
        if not valid.valid:
            raise RuntimeError("Endpoint collision/state check failed")
        motion = MotionPlanRequest(
            group_name=GROUP, pipeline_id="ompl", start_state=scene.robot_state,
            allowed_planning_time=args.planning_time_s,
            num_planning_attempts=args.planning_attempts,
            max_velocity_scaling_factor=1., max_acceleration_scaling_factor=1.,
            path_constraints=boundary(),
            goal_constraints=[Constraints(joint_constraints=[
                JointConstraint(joint_name=k, position=float(value),
                                tolerance_above=.0005, tolerance_below=.0005, weight=1.)
                for k, value in zip(JOINTS, goal_q)
            ])],
        )
        started = time.monotonic()
        response = request(GetMotionPlan, "/plan_kinematic_path",
                           GetMotionPlan.Request(motion_plan_request=motion),
                           timeout=max(40., args.planning_time_s+10.))
        result = response.motion_plan_response
        report.update(plan_wall_s=time.monotonic()-started, plan_code=result.error_code.val,
                      points=len(result.trajectory.joint_trajectory.points),
                      planning_attempts=args.planning_attempts,
                      planning_time_s=args.planning_time_s,
                      max_velocity_scaling_factor=1., max_acceleration_scaling_factor=1.)
        if result.error_code.val != 1:
            raise RuntimeError(f"Motion plan rejected: {result.error_code.val}")
        with (args.output / "trajectory.json").open("x") as stream:
            json.dump(message_to_ordereddict(result.trajectory), stream)
        with (args.output / "service_reported_start_state.json").open("x") as stream:
            json.dump(message_to_ordereddict(result.trajectory_start), stream)
        # Inspect the same modeled point along the returned joint samples.
        qs = dict(known)
        tip_path = []
        for point in result.trajectory.joint_trajectory.points:
            qs.update(zip(result.trajectory.joint_trajectory.joint_names, point.positions))
            pose = model(np.array([qs[k] for k in JOINTS]))
            tip_path.append((pose[:3, 3] + pose[:3, :3] @ offset).tolist())
        report["tip_path_m"] = tip_path
        report["minimum_tip_z_m"] = float(np.min(np.array(tip_path)[:, 2]))
    except Exception as error:
        report["error"] = str(error)
    finally:
        with (args.output / "report.json").open("x") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
        print(json.dumps({k: v for k, v in report.items() if k not in ("logs", "tip_path_m")},
                         indent=2), flush=True)
        node.destroy_node()
        if own_ros:
            rclpy.shutdown()


if __name__ == "__main__":
    main()
