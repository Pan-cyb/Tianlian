"""Open the right jaw once for release or initialization; no arm motion."""

import argparse
import json
import os
from pathlib import Path
import time

from run_y2m_loading import save
from y2m_gripper_feedback import (
    diagnostic_level, feedback_problem, jaw_is_open, wait_for_feedback,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--release-authorized", action="store_true")
    args = parser.parse_args(argv)
    if not args.release_authorized or (
            os.getenv("ROS_DOMAIN_ID"), os.getenv("ROS_LOCALHOST_ONLY")) != ("25", "0"):
        parser.error("Authorized release on live domain 25 required")
    args.output.mkdir(parents=True, exist_ok=False)
    import rclpy
    from diagnostic_msgs.msg import DiagnosticArray
    from sensor_msgs.msg import JointState

    own_ros = not rclpy.ok()
    if own_ros:
        rclpy.init()
    node = rclpy.create_node("y2m_loading_release", enable_rosout=False,
                             start_parameter_services=False)
    latest, receipt = None, None
    report = dict(command_sent=False, arm_commanded=False, release_confirmed=False,
                  already_open=False)

    def text(value):
        return value.decode() if isinstance(value, bytes) else str(value)

    def receive(message):
        nonlocal latest, receipt
        stamp = message.header.stamp.sec*10**9 + message.header.stamp.nanosec
        if abs(time.time_ns()-stamp) > 10**9:
            return
        for status in message.status:
            if text(status.name) == "right_jaw":
                latest = dict(stamp_ns=stamp, level=diagnostic_level(status.level),
                              values={text(v.key): text(v.value) for v in status.values})
                receipt = time.monotonic()

    node.create_subscription(DiagnosticArray, "/fd_robot/manipulator/gripper_status", receive, 10)
    publisher = node.create_publisher(JointState, "/fd_robot/manipulator/joint_state_cmd", 10)
    try:
        wait_for_feedback(
            lambda timeout: rclpy.spin_once(node, timeout_sec=timeout),
            lambda: receipt is not None and
            (jaw_is_open(latest["values"]) or publisher.get_subscription_count() > 0))
        problem = feedback_problem(latest["values"] if latest else {}, receipt,
                                   time.monotonic(), latest["level"] if latest else 0)
        if problem:
            raise RuntimeError(problem)
        report["before"] = latest
        report["already_open"] = jaw_is_open(latest["values"])
        if report["already_open"]:
            sent = latest["stamp_ns"] - 1
        else:
            if publisher.get_subscription_count() < 1:
                raise RuntimeError("No jaw command subscriber")
            sent = time.time_ns()
            command = JointState(name=["right_jaw"], position=[1000.])
            command.header.stamp = node.get_clock().now().to_msg()
            publisher.publish(command)
            report.update(command_sent=True, command_stamp_ns=sent)
        distinct = set()
        end = time.monotonic()+8
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=.05)
            problem = feedback_problem(latest["values"], receipt, time.monotonic(),
                                       latest["level"])
            if problem:
                raise RuntimeError(problem)
            if latest["stamp_ns"] <= sent:
                continue
            if jaw_is_open(latest["values"]):
                distinct.add(latest["stamp_ns"])
                if len(distinct) >= 3:
                    report["release_confirmed"] = True
                    break
            else:
                distinct.clear()
        if not report["release_confirmed"]:
            raise RuntimeError("Release not confirmed; do not retry automatically")
    except (Exception, KeyboardInterrupt) as error:
        report["error"] = str(error) or "Interrupted"
    finally:
        report["after"] = latest
        save(args.output / "release.json", report)
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        if report.get("error"):
            print(f"Release failed: {report['error']}", flush=True)
        node.destroy_node()
        if own_ros:
            rclpy.shutdown()
    if not report["release_confirmed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
