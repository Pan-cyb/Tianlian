"""Save a few color frames for offline workpiece recognition; no control clients."""

import argparse
import json
import os
from pathlib import Path
import time

import cv2
from cv_bridge import CvBridge
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image


TOPIC = "/camera/camera_head/color/image_raw"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--initialize-head", action="store_true",
                        help="Set live head pitch to +25 degrees before capturing")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    if args.initialize_head and (os.getenv("ROS_DOMAIN_ID"), os.getenv("ROS_LOCALHOST_ONLY")) != ("25", "0"):
        parser.error("--initialize-head requires ROS_DOMAIN_ID=25 ROS_LOCALHOST_ONLY=0")
    bridge = CvBridge()
    frames = []
    rclpy.init()
    node = rclpy.create_node("y2m_yolo_head_camera_probe", enable_rosout=False,
                             start_parameter_services=False)

    def on_image(msg):
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        now = time.monotonic()
        if (msg.width, msg.height) != (640, 480) or abs(time.time_ns() - stamp) > 2e9:
            return
        if frames and (stamp <= frames[-1][0] or now - frames[-1][1] < 0.65):
            return
        frames.append((stamp, now, msg.header.frame_id, bridge.imgmsg_to_cv2(msg, "bgr8")))

    try:
        if args.initialize_head:
            from initialize_y2m_head import ensure_head
            print(json.dumps(ensure_head(node)), flush=True)
        node.create_subscription(Image, TOPIC, on_image, qos_profile_sensor_data)
        deadline = time.monotonic() + 12.0
        while len(frames) < 3 and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.25)
        if len(frames) != 3:
            raise SystemExit(f"Received only {len(frames)} fresh 640x480 frames")
        args.output.mkdir()
        metadata = []
        for i, (stamp, _, frame, image) in enumerate(frames, 1):
            name = f"head_{i:02}.png"
            if not cv2.imwrite(str(args.output / name), image):
                raise RuntimeError(f"Failed to write {name}")
            metadata.append({"file": name, "stamp_ns": stamp, "frame_id": frame})
        (args.output / "source.json").write_text(
            json.dumps({"topic": TOPIC, "frames": metadata}, indent=2) + "\n", encoding="utf-8"
        )
        print(f"Saved {len(frames)} frames to {args.output}")
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
