"""Execute one explicitly authorized, saved hover path; no gripper commands."""

import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from y2m_planning_scene import read_planning_scene
from y2m_path_validation import validate_path_states
from y2m_endpoint_settling import START_TOLERANCE_RAD, wait_for_settled_endpoint
from y2m_body_tolerances import nonmoving_joint_tolerance
from y2m_gripper_feedback import (
    diagnostic_level, feedback_problem, opening_matches, wait_for_feedback, jaw_is_open,
    confirm_uncommanded_open,
)


def jaw_matches(values, expected):
    if values.get("error_code") != "0":
        return False
    try:
        opening = int(values["openlen"])
    except (KeyError, ValueError, TypeError):
        return False
    if expected == "open":
        return jaw_is_open(values)
    # Opening/state monitoring does not establish that an object is present.
    return ((opening_matches(values, 400) and values.get("status") == "4") or
            (400 < opening < 1000 and values.get("status") == "6"))


def distance_to_joint_path(path, positions):
    """Distance to continuous joint segments, not to sparse waypoint vertices."""
    path = np.asarray(path, float)
    positions = np.asarray(positions, float)
    origins = path[:-1]
    deltas = np.diff(path, axis=0)
    lengths = np.sum(deltas*deltas, axis=1)
    fractions = np.divide(
        np.sum((positions-origins)*deltas, axis=1), lengths,
        out=np.zeros_like(lengths), where=lengths > 1e-16,
    )
    closest = origins + np.clip(fractions, 0., 1.)[:, None]*deltas
    return float(np.min(np.max(np.abs(closest-positions), axis=1)))


def arm_joint_names(arm):
    if arm not in ("left", "right"):
        raise ValueError(f"Unknown arm: {arm}")
    return [f"{arm}_tl_robot_joint{i}" for i in range(1, 8)]


def trajectory_arm(data):
    names = data["joint_trajectory"]["joint_names"]
    for arm in ("left", "right"):
        if names == arm_joint_names(arm):
            return arm
    raise ValueError("Expected a single-arm-only timed trajectory")


def slow_trajectory(data, factor, arm="right"):
    if factor < 1 or not math.isfinite(factor):
        raise ValueError("Time scale must be finite and >= 1")
    data = deepcopy(data)
    tr = data["joint_trajectory"]
    expected = arm_joint_names(arm)
    if tr["joint_names"] != expected or len(tr["points"]) < 2:
        raise ValueError(f"Expected a {arm}-arm-only timed trajectory")
    stamps = []
    for point in tr["points"]:
        for field in ("positions", "velocities", "accelerations"):
            values = point.get(field, [])
            if len(values) != 7 or not all(map(math.isfinite, values)):
                raise ValueError(f"Bad trajectory {field}")
        stamp = point["time_from_start"]
        ns = stamp["sec"] * 10**9 + stamp["nanosec"]
        stamps.append(ns)
        stamp["sec"], stamp["nanosec"] = divmod(round(ns * factor), 10**9)
        point["velocities"] = [v / factor for v in point["velocities"]]
        point["accelerations"] = [v / factor**2 for v in point["accelerations"]]
    if stamps[0] != 0 or any(b <= a for a, b in zip(stamps, stamps[1:])):
        raise ValueError("Trajectory time must strictly increase from zero")
    if any(abs(v) > 1e-5 for p in (tr["points"][0], tr["points"][-1])
           for v in p["velocities"]):
        raise ValueError("Trajectory must start and finish at rest")
    return data


def validate_no_motion_path(data):
    tr = data["joint_trajectory"]
    positions = np.array([p["positions"] for p in tr["points"]])
    if (data.get("multi_dof_joint_trajectory", {}).get("points") or
            np.max(np.abs(positions-positions[0])) > 1e-8 or
            any(abs(v) > 1e-8 for p in tr["points"]
                for field in ("velocities", "accelerations") for v in p[field])):
        raise ValueError("No-motion plan contains changing positions or derivatives")


def main(argv=None):
    entered = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute-authorized-hover", action="store_true")
    parser.add_argument("--time-scale", type=float, default=1.)
    parser.add_argument("--arm", choices=("left", "right"), default="right")
    parser.add_argument("--jaw-state", choices=("open", "holding"),
                        help="Workflow opening/state monitoring, not object-presence detection")
    args = parser.parse_args(argv)
    if not args.execute_authorized_hover:
        parser.error("Explicit hover execution flag required")
    if (os.getenv("ROS_DOMAIN_ID"), os.getenv("ROS_LOCALHOST_ONLY")) != ("25", "0"):
        parser.error("Expected authorized live domain 25")
    if args.output.exists():
        parser.error("Output already exists")

    import rclpy
    from rclpy.action import ActionClient
    from rclpy.qos import qos_profile_sensor_data
    from rcl_interfaces.srv import GetParameters
    from sensor_msgs.msg import JointState
    from diagnostic_msgs.msg import DiagnosticArray
    from moveit_msgs.action import ExecuteTrajectory
    from moveit_msgs.msg import RobotTrajectory, PlanningSceneComponents
    from moveit_msgs.srv import GetPlanningScene, GetStateValidity
    from rosidl_runtime_py.set_message import set_message_fields

    metadata = json.loads((args.plan / "report.json").read_text())
    if metadata.get("plan_code") != 1 or not metadata.get("endpoint_valid"):
        raise ValueError("Plan did not pass its original checks")
    if metadata.get("arm", args.arm) != args.arm:
        raise ValueError("Plan arm does not match execution arm")
    source = (args.plan / "trajectory.json").read_bytes()
    slowed = slow_trajectory(json.loads(source), args.time_scale, arm=args.arm)
    no_motion = metadata.get("no_motion_required", False)
    if no_motion:
        validate_no_motion_path(slowed)
    tr = slowed["joint_trajectory"]
    names = tr["joint_names"]
    feedback_names = arm_joint_names("left")+arm_joint_names("right")
    inactive_arm = "right" if args.arm == "left" else "left"
    path = np.array([p["positions"] for p in tr["points"]])
    start_file = json.loads((args.plan / "start_state.json").read_text())["joint_state"]
    expected = dict(zip(start_file["name"], start_file["position"]))
    if max(abs(expected[k] - path[0, i]) for i, k in enumerate(names)) > .002:
        raise ValueError("Saved start snapshot differs from trajectory first point")
    duration = tr["points"][-1]["time_from_start"]
    duration = duration["sec"] + duration["nanosec"] / 1e9
    args.output.mkdir(parents=True)
    report = dict(
        operation=metadata.get("operation", "hover"),
        arm=args.arm,
        no_motion_required=bool(no_motion),
        execution_requested=False, gripper_commanded=False,
        source_trajectory_sha256=hashlib.sha256(source).hexdigest(),
        duration_s=duration, time_scale=args.time_scale, events=[], joint_samples=[],
        outcome="precheck", jaw_samples=[], entered_monotonic_s=entered,
        source_stages=metadata.get("source_stages", []),
        planned_junctions=metadata.get("junctions", []),
    )
    with (args.output / "slowed_trajectory.json").open("x") as stream:
        json.dump(slowed, stream)
    own_ros = not rclpy.ok()
    if own_ros:
        rclpy.init()
    node = rclpy.create_node("y2m_authorized_hover_once", enable_rosout=False,
                             start_parameter_services=False)
    latest, receipt = {}, None
    jaw, jaw_receipt, jaw_level = {}, None, 0
    handle = None
    result_future = None
    action = ActionClient(node, ExecuteTrajectory, "/execute_trajectory")
    clients = {}

    def request(node, service, name, payload):
        started = time.monotonic()
        try:
            if name not in clients:
                client = node.create_client(service, name)
                clients[name] = client
                if not client.wait_for_service(timeout_sec=4):
                    raise RuntimeError(f"Service unavailable: {name}")
            future = clients[name].call_async(payload)
            rclpy.spin_until_future_complete(node, future, timeout_sec=8)
            if not future.done():
                raise RuntimeError(f"Service timed out: {name}")
            return future.result()
        finally:
            finished = time.monotonic()
            report.setdefault("service_events", []).append(
                dict(service=name, event="request_finished",
                     elapsed_s=finished-started, started_monotonic_s=started,
                     finished_monotonic_s=finished))

    def receive(msg):
        nonlocal receipt, latest
        if len(msg.name) != len(msg.position):
            return
        values = dict(zip(msg.name, msg.position))
        if not all(k in values and math.isfinite(values[k]) for k in feedback_names):
            return
        ns = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        if abs(time.time_ns() - ns) > 10**9:
            return
        latest, receipt = values, time.monotonic()
        report["joint_samples"].append(dict(stamp_ns=ns, positions=values,
                                            received_monotonic_s=receipt))

    node.create_subscription(JointState, "/tl_driver/current_joint_states",
                             receive, qos_profile_sensor_data)

    def receive_jaw(msg):
        nonlocal jaw, jaw_receipt, jaw_level
        ns = msg.header.stamp.sec*10**9 + msg.header.stamp.nanosec
        if abs(time.time_ns()-ns) > 10**9:
            return
        def text(value):
            return value.decode() if isinstance(value, bytes) else str(value)
        for status in msg.status:
            if text(status.name) == "right_jaw":
                jaw = {text(v.key): text(v.value) for v in status.values}
                jaw_receipt = time.monotonic()
                jaw_level = diagnostic_level(status.level)
                report["jaw_samples"].append(dict(
                    stamp_ns=ns, received_monotonic_s=jaw_receipt,
                    level=jaw_level, values=jaw.copy()))

    def check_jaw():
        if not args.jaw_state:
            return
        problem = feedback_problem(jaw, jaw_receipt, time.monotonic(), jaw_level)
        if problem:
            raise RuntimeError(problem)
        if not jaw_matches(jaw, args.jaw_state):
            raise RuntimeError(
                f"Jaw state mismatch: expected={args.jaw_state}, "
                f"openlen={jaw.get('openlen')}, status={jaw.get('status')}, "
                f"error_code={jaw.get('error_code')}, follow={jaw.get('follow')}, "
                f"follow_target={jaw.get('follow_target')}")

    if args.jaw_state:
        node.create_subscription(DiagnosticArray, "/fd_robot/manipulator/gripper_status",
                                 receive_jaw, 10)
    try:
        precheck_started = time.monotonic()
        report["subscriptions_ready_monotonic_s"] = precheck_started
        report["setup_elapsed_s"] = precheck_started-entered
        feedback_started = time.monotonic()
        wait_for_feedback(
            lambda timeout: rclpy.spin_once(node, timeout_sec=timeout),
            lambda: receipt is not None and time.monotonic()-receipt <= .5
            and (not args.jaw_state or jaw_receipt is not None))
        report["feedback_wait_s"] = time.monotonic()-feedback_started
        if receipt is None or time.monotonic() - receipt > .5:
            raise RuntimeError("No fresh dual-arm feedback")
        if (args.jaw_state == "open" and jaw.get("status") == "4"
                and jaw.get("follow_target") == "-1"):
            started = time.monotonic()
            confirm_uncommanded_open(
                lambda timeout: rclpy.spin_once(node, timeout_sec=timeout),
                lambda: report["jaw_samples"][-1])
            report["startup_open_confirmation_s"] = time.monotonic()-started
        check_jaw()
        before = latest.copy()
        if max(abs(before[k] - expected[k]) for k in names) > START_TOLERANCE_RAD:
            raise RuntimeError("Robot no longer at saved trajectory start")
        model = request(node, GetParameters, "/move_group/get_parameters",
                        GetParameters.Request(names=["robot_description"]))
        raw = model.values[0].string_value
        if hashlib.sha256(raw.encode()).hexdigest() != \
                "9b1946de76396a29a7f43068e93788a80eaa736f5f438e3df21b67147dd9ffd2":
            raise RuntimeError("Online model changed")
        scene = read_planning_scene(
            node, GetPlanningScene,
            GetPlanningScene.Request(components=PlanningSceneComponents(components=1023)),
            rclpy.spin_until_future_complete,
            record=lambda event: report.setdefault("service_events", []).append(event),
        ).scene
        state = scene.robot_state
        slots = {k: i for i, k in enumerate(state.joint_state.name)}
        if max(abs(state.joint_state.position[slots[k]] - before[k]) for k in names) > .005:
            raise RuntimeError("Scene differs from measured start")
        for k, value in expected.items():
            if k not in names and k in slots:
                tolerance = nonmoving_joint_tolerance(k)
                if abs(state.joint_state.position[slots[k]] - value) > tolerance:
                    raise RuntimeError(
                        f"Nonmoving model joint changed: {k}; saved={value:.9f}, "
                        f"live={state.joint_state.position[slots[k]]:.9f}, "
                        f"tolerance={tolerance:.9f}")
        # Keep every knot and the final live-state check, but overlap service round trips.
        validate_path_states(
            node, GetStateValidity, state, names, path, rclpy.spin_until_future_complete,
            group_name=f"arm{args.arm}_group",
            record=lambda event: report.setdefault("service_events", []).append(event))
        if not no_motion and not action.wait_for_server(timeout_sec=5):
            raise RuntimeError("MoveIt execution action unavailable")
        if time.monotonic() - receipt > .5 or max(abs(latest[k]-before[k]) for k in names) > .005:
            raise RuntimeError("Robot moved during prechecks")
        check_jaw()
        if no_motion:
            report.update(outcome="already_at_target_no_motion",
                          endpoint_joint_error_rad=max(
                              abs(latest[k]-path[-1, i]) for i, k in enumerate(names)),
                          precheck_elapsed_s=time.monotonic()-precheck_started)
            return
        trajectory = RobotTrajectory()
        set_message_fields(trajectory, slowed)
        goal = ExecuteTrajectory.Goal(trajectory=trajectory)
        report["execution_requested"] = True
        report["precheck_elapsed_s"] = time.monotonic()-precheck_started
        report["goal_send_monotonic_s"] = time.monotonic()
        future = action.send_goal_async(
            goal, feedback_callback=lambda fb: report["events"].append(
                dict(state=fb.feedback.state, monotonic_s=time.monotonic())),
        )
        rclpy.spin_until_future_complete(node, future, timeout_sec=10)
        if not future.done():
            raise RuntimeError("Execution goal response unknown; do not resend")
        handle = future.result()
        if not handle.accepted:
            raise RuntimeError("Execution goal rejected")
        report["goal_accepted"] = True
        report["goal_uuid"] = [int(value) for value in handle.goal_id.uuid]
        result_future = handle.get_result_async()
        end = time.monotonic() + duration + 20
        while not result_future.done() and time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=.02)
            if receipt is None or time.monotonic() - receipt > .5:
                raise RuntimeError("Feedback stale during execution")
            check_jaw()
            q = np.array([latest[k] for k in names])
            if np.any(q < path.min(axis=0)-.035) or np.any(q > path.max(axis=0)+.035):
                raise RuntimeError("Measured motion exceeded planned joint envelope")
            if distance_to_joint_path(path, q) > .05:
                raise RuntimeError("Measured motion deviated from saved path")
            if any(abs(latest[k]-before[k]) > .01 for k in feedback_names
                   if k.startswith(inactive_arm+"_")):
                raise RuntimeError(f"Unexpected {inactive_arm}-arm movement")
        if not result_future.done():
            raise RuntimeError("Execution result timeout")
        result = result_future.result()
        report["action_status"] = result.status
        report["moveit_error_code"] = result.result.error_code.val
        if result.status == 4 and result.result.error_code.val == 1:
            def settling_health():
                check_jaw()
                if receipt is None or time.monotonic()-receipt > .5:
                    raise RuntimeError("Feedback stale while confirming settled endpoint")
                if any(abs(latest[k]-before[k]) > .01 for k in feedback_names
                       if k.startswith(inactive_arm+"_")):
                    raise RuntimeError(f"Unexpected {inactive_arm}-arm movement while settling")
            report["settled_feedback"] = wait_for_settled_endpoint(
                lambda timeout: rclpy.spin_once(node, timeout_sec=timeout),
                lambda: report["joint_samples"][-1] if report["joint_samples"] else None,
                dict(zip(names, path[-1])), check_health=settling_health)
        report["endpoint_joint_error_rad"] = max(
            abs(latest[k]-path[-1, i]) for i, k in enumerate(names))
        report["outcome"] = (
            "action_succeeded_endpoint_matched"
            if result.status == 4 and result.result.error_code.val == 1
            and report["endpoint_joint_error_rad"] <= START_TOLERANCE_RAD
            else "execution_not_confirmed")
        print(json.dumps({k: v for k, v in report.items()
                          if k not in ("joint_samples", "jaw_samples")},
                         indent=2), flush=True)
    except (Exception, KeyboardInterrupt) as error:
        report["error"] = str(error)
        report["outcome"] = "stopped_or_blocked"
        if handle is not None and handle.accepted and (result_future is None or not result_future.done()):
            cancel = handle.cancel_goal_async()
            rclpy.spin_until_future_complete(node, cancel, timeout_sec=5)
            report["cancel_response_received"] = cancel.done()
            if cancel.done():
                report["canceling_goals"] = len(cancel.result().goals_canceling)
            if result_future is not None:
                rclpy.spin_until_future_complete(node, result_future, timeout_sec=10)
                if result_future.done():
                    final = result_future.result()
                    report["terminal_status_after_cancel"] = final.status
                    report["terminal_moveit_code_after_cancel"] = final.result.error_code.val
                else:
                    report["terminal_state_unknown_do_not_resend"] = True
        if result_future is not None and result_future.done():
            final = result_future.result()
            report["terminal_status_after_error"] = final.status
            report["terminal_moveit_code_after_error"] = final.result.error_code.val
            if latest:
                report["endpoint_joint_error_rad"] = max(
                    abs(latest[k]-path[-1, i]) for i, k in enumerate(names))
        print(json.dumps(dict(outcome=report["outcome"], error=str(error),
                              execution_requested=report["execution_requested"])), flush=True)
    finally:
        with (args.output / "execution.json").open("x") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
        action.destroy()
        node.destroy_node()
        if own_ros:
            rclpy.shutdown()


if __name__ == "__main__":
    main()
