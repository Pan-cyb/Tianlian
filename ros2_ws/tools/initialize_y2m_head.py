"""Set the workcell pitch to +25 degrees, then wait for reported pose and a fresh image."""

import argparse
import json
import math
import os
import time

import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float32
from y2m_body_tolerances import HEAD_TOLERANCE_DEG


POSE_TOPIC = "/fd_robot/head/current_pose"
COMMAND_TOPIC = "/fd_robot/head_up_move"
IMAGE_TOPIC = "/camera/camera_head/color/image_raw"
TARGET_DEG = 25.0


class PitchWindow:
    """Require distinct, fresh samples near target for one second."""

    def __init__(self):
        self.last_stamp = 0
        self.last_receive = None
        self.pitch_deg = None
        self.since = None
        self.count = 0
        self.low = math.inf
        self.high = -math.inf

    def update(self, message, now, wall_ns):
        stamp = message.header.stamp.sec * 10**9 + message.header.stamp.nanosec
        if stamp <= self.last_stamp or abs(wall_ns - stamp) > 1_000_000_000:
            return
        if len(message.name) != len(message.position) or message.name.count("upper") != 1:
            return
        angle = math.degrees(message.position[message.name.index("upper")])
        if not math.isfinite(angle):
            self.since = None
            return
        gap = self.last_receive is not None and now - self.last_receive > .6
        self.last_stamp, self.last_receive, self.pitch_deg = stamp, now, angle
        if abs(angle - TARGET_DEG) > HEAD_TOLERANCE_DEG:
            self.since = None
            return
        if self.since is None or gap or max(self.high, angle) - min(self.low, angle) > .4:
            self.since, self.count, self.low, self.high = now, 0, angle, angle
        self.count += 1
        self.low, self.high = min(self.low, angle), max(self.high, angle)

    def stable(self, now):
        return (self.since is not None and self.count >= 5 and now - self.since >= 1.
                and now - self.last_receive <= .6)


def ensure_head(node, *, check_only=False, timeout=20.):
    """Reusable task-entry initialization. Failure raises and stops the caller."""
    window = PitchWindow()
    image = {}
    sent_at = None
    stable_since = None
    pose_sub = node.create_subscription(
        JointState, POSE_TOPIC,
        lambda m: window.update(m, time.monotonic(), time.time_ns()), qos_profile_sensor_data,
    )

    def on_image(message):
        stamp = message.header.stamp.sec * 10**9 + message.header.stamp.nanosec
        if (message.width, message.height) == (640, 480) and abs(time.time_ns() - stamp) < 1e9:
            image.update(stamp_ns=stamp, received=time.monotonic(), frame_id=message.header.frame_id)

    image_sub = node.create_subscription(Image, IMAGE_TOPIC, on_image, qos_profile_sensor_data)
    pub = None if check_only else node.create_publisher(Float32, COMMAND_TOPIC, 10)
    started = time.monotonic()
    try:
        while rclpy.ok() and time.monotonic() - started < timeout:
            rclpy.spin_once(node, timeout_sec=.05)
            now = time.monotonic()
            if window.last_receive is None or now - window.last_receive > .6:
                stable_since = None
                continue
            if window.stable(now):
                if stable_since is None:
                    stable_since = now
                if image.get("received", 0) >= stable_since and now - image["received"] < .6:
                    return {
                        "target_pitch_deg": TARGET_DEG, "reported_pitch_deg": window.pitch_deg,
                        "command_sent": sent_at is not None, "pose_stamp_ns": window.last_stamp,
                        "image_stamp_ns": image["stamp_ns"], "image_frame": image["frame_id"],
                        "verification": "reported_pose_stable_and_fresh_image",
                        "note": "HH pose can be command-estimated. Verify physical view at first use.",
                    }
            else:
                stable_since = None
            if (not check_only and sent_at is None
                    and abs(window.pitch_deg - TARGET_DEG) > HEAD_TOLERANCE_DEG
                    and pub.get_subscription_count() > 0):
                pub.publish(Float32(data=TARGET_DEG))
                sent_at = now
                node.get_logger().info("Sent pitch +25 deg once, waiting for reported pose and image")
        raise RuntimeError(
            f"Head initialization timed out: pitch={window.pitch_deg}, "
            f"command_sent={sent_at is not None}, fresh_image={bool(image)}"
        )
    finally:
        node.destroy_subscription(pose_sub)
        node.destroy_subscription(image_sub)
        if pub is not None:
            node.destroy_publisher(pub)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Read pose and image without sending a command")
    args = parser.parse_args()
    if (os.getenv("ROS_DOMAIN_ID"), os.getenv("ROS_LOCALHOST_ONLY")) != ("25", "0"):
        parser.error("Use ROS_DOMAIN_ID=25 ROS_LOCALHOST_ONLY=0")
    rclpy.init()
    node = rclpy.create_node("y2m_workcell_head_init", enable_rosout=False,
                             start_parameter_services=False)
    try:
        print(json.dumps(ensure_head(node, check_only=args.check_only), indent=2), flush=True)
    except RuntimeError as exc:
        parser.exit(1, f"{exc}\n")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
