"""One authorized right-jaw target-400 trial; records diagnostics and never lifts."""

import argparse
import json
import os
from pathlib import Path
import time
from y2m_gripper_feedback import (
    diagnostic_level, feedback_problem, opening_matches, wait_for_feedback, jaw_is_open,
)


def closure_kind(values, position_completion=False):
    """A reached opening is not evidence that an object is present."""
    if values.get("error_code") != "0":
        return None
    try:
        opening = int(values["openlen"])
    except (KeyError, ValueError, TypeError):
        return None
    if values.get("status") == "6" and 400 < opening < 1000:
        return "object_gripped_reported_not_physically_verified"
    if position_completion and values.get("status") == "4" and opening_matches(values, 400):
        return "position_reached_object_presence_unverified"
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--close-authorized", action="store_true")
    parser.add_argument("--position-completion", action="store_true",
                        help="Accept stable target-400 feedback; does not prove object presence")
    args = parser.parse_args(argv)
    if not args.close_authorized or (
            os.getenv("ROS_DOMAIN_ID"), os.getenv("ROS_LOCALHOST_ONLY")) != ("25", "0"):
        parser.error("Explicit authorized right-jaw trial on domain 25 required")
    if args.output.exists():
        parser.error("Output already exists")

    import rclpy
    from diagnostic_msgs.msg import DiagnosticArray
    from sensor_msgs.msg import JointState

    own_ros = not rclpy.ok()
    if own_ros:
        rclpy.init()
    node = rclpy.create_node("y2m_authorized_gripper_trial",
                             enable_rosout=False, start_parameter_services=False)
    latest = None
    receipt = None
    readings = []
    report = dict(command_sent=False, target=400, units="normalized_0_to_1000",
                  lifted=False, outcome="precheck")

    def text(value):
        return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else str(value)

    def receive(message):
        nonlocal latest, receipt
        ns = message.header.stamp.sec*10**9 + message.header.stamp.nanosec
        if abs(time.time_ns()-ns) > 10**9:
            return
        for status in message.status:
            if text(status.name) != "right_jaw":
                continue
            values = {text(v.key): text(v.value) for v in status.values}
            latest = dict(stamp_ns=ns, values=values, level=diagnostic_level(status.level))
            receipt = time.monotonic()
            readings.append(latest)

    node.create_subscription(DiagnosticArray, "/fd_robot/manipulator/gripper_status",
                             receive, 10)
    publisher = node.create_publisher(JointState, "/fd_robot/manipulator/joint_state_cmd", 10)
    try:
        wait_for_feedback(
            lambda timeout: rclpy.spin_once(node, timeout_sec=timeout),
            lambda: receipt is not None and publisher.get_subscription_count() > 0)
        problem = feedback_problem(latest["values"] if latest else {}, receipt,
                                   time.monotonic(), latest["level"] if latest else 0)
        if problem:
            raise RuntimeError(problem)
        if not jaw_is_open(latest["values"]):
            raise RuntimeError("Expected stationary, fully open right jaw")
        if publisher.get_subscription_count() < 1:
            raise RuntimeError("No command subscriber")
        report["before"] = latest
        sent = time.time_ns()
        command = JointState(name=["right_jaw"], position=[400.])
        command.header.stamp = node.get_clock().now().to_msg()
        publisher.publish(command)
        report["command_sent"] = True
        report["command_stamp_ns"] = sent
        report["outcome"] = "closure_sent_not_yet_confirmed"
        consecutive = set()
        kind = None
        stable_since = None
        end = time.monotonic()+8
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=.05)
            problem = feedback_problem(latest["values"], receipt, time.monotonic(),
                                       latest["level"])
            if problem:
                raise RuntimeError(problem)
            if latest["stamp_ns"] <= sent:
                continue
            observed = closure_kind(latest["values"], args.position_completion)
            if observed is not None:
                if observed != kind:
                    consecutive.clear()
                    stable_since = time.monotonic()
                    kind = observed
                consecutive.add(latest["stamp_ns"])
                dwell_met = not args.position_completion or (
                    time.monotonic() - stable_since >= .5)
                if len(consecutive) >= 3 and dwell_met:
                    report["outcome"] = observed
                    break
            else:
                consecutive.clear()
                kind, stable_since = None, None
        report["after"] = latest
        if report["outcome"] not in (
                "object_gripped_reported_not_physically_verified",
                "position_reached_object_presence_unverified"):
            report["outcome"] = "no_reliable_object_gripped_confirmation_no_lift"
    except (Exception, KeyboardInterrupt) as error:
        report["error"] = str(error)
    finally:
        report["diagnostics"] = readings
        args.output.mkdir(parents=True)
        with (args.output / "gripper_trial.json").open("x") as stream:
            json.dump(report, stream, indent=2)
        print(json.dumps({k: v for k, v in report.items() if k != "diagnostics"},
                         indent=2), flush=True)
        node.destroy_node()
        if own_ros:
            rclpy.shutdown()


if __name__ == "__main__":
    main()
