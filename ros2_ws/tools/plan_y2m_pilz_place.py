"""Plan/compare Pilz place paths. Never sends a robot execution command."""

import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from run_y2m_loading import read, save, resolved
from y2m_trajectory_chain import endpoint_state
from execute_y2m_checked_hover import slow_trajectory


JOINTS = [f"right_tl_robot_joint{i}" for i in range(1, 8)]


def make_fk(model_path):
    root = ET.parse(model_path).getroot()
    by_child = {joint.find("child").get("link"): joint for joint in root.findall("joint")}
    chain, link = [], "right_tl_robot_link7"
    while link != "base_link":
        joint = by_child[link]
        origin = joint.find("origin")
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_euler(
            "xyz", list(map(float, origin.get("rpy", "0 0 0").split()))).as_matrix()
        transform[:3, 3] = list(map(float, origin.get("xyz", "0 0 0").split()))
        chain.append((joint, transform, np.array(list(map(
            float, joint.find("axis").get("xyz").split())))))
        link = joint.find("parent").get("link")
    chain.reverse()

    def fk(state):
        js = state["joint_state"]
        values = dict(zip(js["name"], js["position"]))
        transform = np.eye(4)
        for joint, origin, axis in chain:
            motion = np.eye(4)
            value = values.get(joint.get("name"), 0.)
            if joint.get("type") in ("revolute", "continuous"):
                motion[:3, :3] = Rotation.from_rotvec(axis*value).as_matrix()
            elif joint.get("type") == "prismatic":
                motion[:3, 3] = axis*value
            transform = transform @ origin @ motion
        return transform

    return fk


def place_waypoints(fk, start, above, seat, blend_radius, guarded_descent):
    if not math.isfinite(blend_radius) or blend_radius < 0:
        raise ValueError("Blend radius must be finite and nonnegative")
    if not .005 <= guarded_descent < .100:
        raise ValueError("Guarded descent must be 5 to <100 mm")
    guard = seat.copy()
    guard[2, 3] += guarded_descent
    if above[2, 3] <= guard[2, 3]:
        raise ValueError("Above point must be higher than guarded descent start")
    if np.linalg.norm(above[:2, 3]-seat[:2, 3]) > .002:
        raise ValueError("Expected vertical fixture entry")
    incoming = np.linalg.norm(above[:3, 3]-fk(start)[:3, 3])
    outgoing = np.linalg.norm(guard[:3, 3]-above[:3, 3])
    if blend_radius >= min(incoming, outgoing):
        raise ValueError("Blend sphere overlaps adjacent endpoints")
    # Keep the existing two segments; the final entry band stays straight.
    return [(above, blend_radius, "free_transfer"),
            (seat, 0., "seat")]


def build_request(waypoints, start, *, group="armright_group",
                  velocity_scale=1., acceleration_scale=1.):
    from geometry_msgs.msg import Pose
    from moveit_msgs.msg import (
        BoundingVolume, Constraints, MotionPlanRequest, MotionSequenceItem,
        OrientationConstraint, PositionConstraint, RobotState,
    )
    from moveit_msgs.srv import GetMotionSequence
    from shape_msgs.msg import SolidPrimitive
    from rosidl_runtime_py.set_message import set_message_fields
    from plan_y2m_right_boundary import boundary

    request = GetMotionSequence.Request()
    for index, (matrix, radius, _) in enumerate(waypoints):
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = map(float, matrix[:3, 3])
        q = Rotation.from_matrix(matrix[:3, :3]).as_quat()
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = map(float, q)
        center = deepcopy(pose)
        center.orientation.x = center.orientation.y = center.orientation.z = 0.
        center.orientation.w = 1.
        pos = PositionConstraint(link_name="right_tl_robot_link7", weight=1.,
                                 constraint_region=BoundingVolume(
                                     primitives=[SolidPrimitive(
                                         type=SolidPrimitive.SPHERE, dimensions=[.0005])],
                                     primitive_poses=[center]))
        pos.header.frame_id = "base_link"
        orient = OrientationConstraint(
            link_name="right_tl_robot_link7", orientation=pose.orientation, weight=1.,
            absolute_x_axis_tolerance=.003, absolute_y_axis_tolerance=.003,
            absolute_z_axis_tolerance=.003)
        orient.header.frame_id = "base_link"
        motion = MotionPlanRequest(
            group_name=group, pipeline_id="pilz_industrial_motion_planner", planner_id="LIN",
            allowed_planning_time=30., num_planning_attempts=1,
            max_velocity_scaling_factor=velocity_scale,
            max_acceleration_scaling_factor=acceleration_scale,
            path_constraints=boundary(),
            goal_constraints=[Constraints(position_constraints=[pos],
                                          orientation_constraints=[orient])])
        if index == 0:
            state = RobotState()
            set_message_fields(state, start)
            state.joint_state.velocity = []
            state.joint_state.effort = []
            motion.start_state = state
        request.request.items.append(MotionSequenceItem(req=motion, blend_radius=radius))
    return request


def validate_path(trajectory, start, fk, goal, guard):
    trajectory = normalize_sequence_knots(trajectory)
    trajectory = slow_trajectory(trajectory, 1.)
    tr = trajectory["joint_trajectory"]
    current = dict(zip(start["joint_state"]["name"], start["joint_state"]["position"]))
    if max(abs(current[name]-q) for name, q in
           zip(tr["joint_names"], tr["points"][0]["positions"])) > 1e-6:
        raise ValueError("Pilz returned a different initial joint state")
    terminal = fk(endpoint_state(start, trajectory))
    if np.linalg.norm(terminal[:3, 3]-goal[:3, 3]) > .002:
        raise ValueError("Pilz final position differs from fixture")
    if Rotation.from_matrix(goal[:3, :3].T @ terminal[:3, :3]).magnitude() > math.radians(.5):
        raise ValueError("Pilz final orientation differs from fixture")
    samples = []
    for a, b in zip(tr["points"], tr["points"][1:]):
        for f in np.linspace(0., 1., 5):
            sample = deepcopy(start)
            mapping = dict(zip(tr["joint_names"],
                               (1-f)*np.array(a["positions"])+f*np.array(b["positions"])))
            sample["joint_state"]["position"] = [
                mapping.get(name, q) for name, q in
                zip(start["joint_state"]["name"], start["joint_state"]["position"])]
            matrix = fk(sample)
            if matrix[1, 3] < -.585775 or matrix[2, 3] < .774033:
                raise ValueError("Pilz samples cross the wrist workspace boundary")
            samples.append((sample, matrix))
    if guard is not None:
        above_band = [index for index, (_, matrix) in enumerate(samples)
                      if matrix[2, 3] >= guard[2, 3]]
        if not above_band:
            raise ValueError("Pilz path does not reach final entry band")
        # The transfer may start lower than the band, away from the fixture.
        # Check the final descent after its last crossing of the band's top.
        entry = samples[above_band[-1]:]
        for _, matrix in entry:
            if (np.linalg.norm(matrix[:2, 3]-goal[:2, 3]) > .002 or
                    Rotation.from_matrix(goal[:3, :3].T @ matrix[:3, :3]).magnitude()
                    > math.radians(.5)):
                raise ValueError("Pilz modified final vertical fixture entry")
    return trajectory, samples


def normalize_sequence_knots(trajectory):
    """Pilz emits duplicate stationary endpoints between zero-blend items."""
    result = deepcopy(trajectory)
    unique = []
    for point in result["joint_trajectory"]["points"]:
        stamp = point["time_from_start"]
        ns = stamp["sec"]*10**9+stamp["nanosec"]
        if unique:
            previous = unique[-1]
            time_before = previous["time_from_start"]
            last_ns = time_before["sec"]*10**9+time_before["nanosec"]
            if ns < last_ns:
                raise ValueError("Pilz time decreases")
            if ns == last_ns:
                if (not np.allclose(point["positions"], previous["positions"], atol=1e-8, rtol=0)
                        or any(abs(v) > 1e-5 for row in (point, previous)
                               for v in row["velocities"])):
                    raise ValueError("Conflicting Pilz points at one timestamp")
                previous["accelerations"] = [0.]*len(previous["positions"])
                continue
        unique.append(point)
    result["joint_trajectory"]["points"] = unique
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--service", default="/y2m_pilz/plan_sequence_path")
    parser.add_argument("--blend-radius-m", type=float, default=.005)
    parser.add_argument("--guarded-descent-m", type=float, default=.040)
    parser.add_argument("--velocity-scale", type=float, default=1.)
    parser.add_argument("--acceleration-scale", type=float, default=1.)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Output exists")
    if not (0 < args.velocity_scale <= 1 and 0 < args.acceleration_scale <= 1):
        parser.error("Scales must be in (0, 1]")
    if os.getenv("ROS_DOMAIN_ID") != "73" or os.getenv("ROS_LOCALHOST_ONLY") != "1":
        parser.error("Pilz review runs only on isolated domain 73 / localhost_only=1")
    import rclpy
    from moveit_msgs.msg import PlanningScene, RobotState
    from moveit_msgs.srv import ApplyPlanningScene, GetMotionSequence, GetStateValidity
    from rcl_interfaces.srv import GetParameters
    from rosidl_runtime_py.convert import message_to_ordereddict
    from rosidl_runtime_py.set_message import set_message_fields
    config = read(args.run / "config.json")
    fk = make_fk(resolved(config, "model"))
    pick = args.run / "pick_plan/endpoint_state.json"
    start = read(pick) if pick.exists() else endpoint_state(
        read(args.run / "descend_120mm_plan/start_state.json"),
        read(args.run / "descend_120mm_plan/trajectory.json"))
    above = fk(endpoint_state(read(args.run / "fixture_above_plan/start_state.json"),
                              read(args.run / "fixture_above_plan/trajectory.json")))
    seat = fk(endpoint_state(read(args.run / "fixture_seat_plan/start_state.json"),
                             read(args.run / "fixture_seat_plan/trajectory.json")))
    args.output.mkdir(parents=True)
    own_ros = not rclpy.ok()
    if own_ros:
        rclpy.init()
    node = rclpy.create_node("y2m_pilz_saved_place_review",
                             enable_rosout=False, start_parameter_services=False)
    report = dict(planning_only=True, execution_requested=False,
                  baseline_run=str(args.run.resolve()), variants={},
                  velocity_scale=args.velocity_scale, acceleration_scale=args.acceleration_scale)
    clients = {}

    def request(kind, name, payload):
        if name not in clients:
            clients[name] = node.create_client(kind, name)
            if not clients[name].wait_for_service(timeout_sec=5.):
                raise RuntimeError(f"Pilz review service unavailable: {name}")
        future = clients[name].call_async(payload)
        rclpy.spin_until_future_complete(node, future, timeout_sec=60.)
        if not future.done():
            raise RuntimeError(f"Pilz review timed out: {name}")
        return future.result()

    try:
        params = request(GetParameters, "/y2m_pilz/move_group/get_parameters",
                         GetParameters.Request(names=["robot_description",
                                                       "robot_description_semantic"]))
        semantic = Path(__file__).resolve().parents[2] / (
            "outputs/y2m_ik_audit_20261209_182659/robot_description_semantic.xml")
        for value, path in zip(params.values, (resolved(config, "model"), semantic)):
            if value.string_value != path.read_text():
                raise RuntimeError(f"Isolated planner model differs from run: {path}")
        # Pilz IK uses the scene's non-arm joints even with a request start state.
        # Match the saved torso/head/other arm before generating any sequence.
        initial = RobotState()
        set_message_fields(initial, start)
        initial.joint_state.velocity = []
        initial.joint_state.effort = []
        scene = PlanningScene(is_diff=True, robot_state=initial)
        applied = request(ApplyPlanningScene, "/y2m_pilz/apply_planning_scene",
                          ApplyPlanningScene.Request(scene=scene))
        if not applied.success:
            raise RuntimeError("Could not set saved state in isolated planning scene")
        report["isolated_scene_state"] = "saved_full_robot_start"
        for name, radius in (("stop", 0.), ("blend", args.blend_radius_m)):
            waypoints = place_waypoints(fk, start, above, seat, radius, args.guarded_descent_m)
            started = time.monotonic()
            batches = [waypoints] if radius else [[point] for point in waypoints]
            guard = seat.copy()
            guard[2, 3] += args.guarded_descent_m
            seed, paths, samples, duration = start, [], [], 0.
            for index, batch in enumerate(batches):
                response = request(GetMotionSequence, args.service,
                                   build_request(batch, seed,
                                                 velocity_scale=args.velocity_scale,
                                                 acceleration_scale=args.acceleration_scale)).response
                if response.error_code.val != 1 or len(response.planned_trajectories) != 1:
                    raise RuntimeError(f"Pilz {name} failed: {response.error_code.val}")
                part = message_to_ordereddict(response.planned_trajectories[0])
                save(args.output / f"{name}_{index}_raw_trajectory.json", part)
                part = normalize_sequence_knots(part)
                part, sampled = validate_path(part, seed, fk, batch[-1][0],
                                               guard if index == len(batches)-1 else None)
                samples.extend(sampled)
                paths.append(part)
                seed = endpoint_state(seed, part)
                last = part["joint_trajectory"]["points"][-1]["time_from_start"]
                duration += last["sec"]+last["nanosec"]/1e9
            for state, _ in samples:
                msg = RobotState()
                set_message_fields(msg, state)
                check = request(GetStateValidity, "/y2m_pilz/check_state_validity",
                                GetStateValidity.Request(robot_state=msg, group_name="armright_group"))
                if not check.valid:
                    raise RuntimeError("Pilz sample is invalid in isolated robot model")
            save(args.output / f"{name}_trajectories.json", paths)
            report["variants"][name] = dict(
                duration_s=duration,
                review_wall_s=time.monotonic()-started,
                blend_radius_m=radius, guarded_descent_m=args.guarded_descent_m,
                sampled_states=len(samples), trajectory_count=len(paths))
        stop, blend = (report["variants"][key]["duration_s"] for key in ("stop", "blend"))
        report.update(status="complete", planned_time_saved_s=stop-blend,
                      planned_time_saved_percent=(stop-blend)/stop*100.,
                      model_sha256=hashlib.sha256(resolved(config, "model").read_bytes()).hexdigest(),
                      limitations="model-only collision scene; no payload/workcell; not hardware acceptance")
    except Exception as error:
        report.update(status="failed", error=str(error))
    finally:
        save(args.output / "report.json", report)
        print(json.dumps(report, indent=2))
        node.destroy_node()
        if own_ros:
            rclpy.shutdown()
    if report["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
