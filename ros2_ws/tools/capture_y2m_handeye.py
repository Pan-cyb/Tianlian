"""Capture one stationary eye-to-hand reference, without control or TF publication."""

import argparse
import json
import math
import os
from pathlib import Path
import time

import cv2
import numpy as np


PATTERN = (5, 4)
IMAGE_TOPIC = "/camera/camera_head/color/image_raw"
INFO_TOPIC = "/camera/camera_head/color/camera_info"
WRIST = "right_tl_robot_link7"


def board_estimates(image, K, D, square_m):
    """Keep both planar PnP solutions; do not certify a unique board pose."""
    if not math.isfinite(square_m) or square_m <= 0:
        raise ValueError("Square size must be finite and positive")
    ok, corners = cv2.findChessboardCornersSB(
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), PATTERN,
        cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY,
    )
    if not ok:
        return dict(detected=False, candidates=[]), image.copy()
    objects = np.array([[x * square_m, y * square_m, 0.]
                        for y in range(PATTERN[1]) for x in range(PATTERN[0])])
    ok, rotations, translations, _ = cv2.solvePnPGeneric(
        objects, corners, K, D, flags=cv2.SOLVEPNP_IPPE,
    )
    candidates = []
    if ok:
        for rvec, tvec in zip(rotations, translations):
            rotation = cv2.Rodrigues(rvec)[0]
            projected = cv2.projectPoints(objects, rvec, tvec, K, D)[0]
            rms = float(np.sqrt(np.mean(np.sum((projected - corners) ** 2, axis=2))))
            matrix = np.eye(4)
            matrix[:3, :3], matrix[:3, 3] = rotation, tvec.ravel()
            candidates.append(dict(
                T_camera_board_m=matrix.tolist(), reprojection_rms_px=rms,
                all_points_in_front=bool(np.all(
                    (objects @ rotation.T + tvec.ravel())[:, 2] > 0)),
            ))
    candidates.sort(key=lambda row: row["reprojection_rms_px"])
    annotated = image.copy()
    cv2.drawChessboardCorners(annotated, PATTERN, corners, True)
    cv2.putText(annotated, "STATIC REFERENCE ONLY - NO MOTION", (8, 24),
                cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 220, 255), 1, cv2.LINE_AA)
    return dict(detected=True, corners_px=corners[:, 0].tolist(),
                corner_order="raw_OpenCV_order_not_cross_pose_verified",
                candidates=candidates), annotated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--square-m", required=True, type=float,
                        help="Physically verified square length, metres")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    if not math.isfinite(args.square_m) or args.square_m <= 0:
        parser.error("--square-m must be finite and positive")
    if (os.getenv("ROS_DOMAIN_ID"), os.getenv("ROS_LOCALHOST_ONLY")) != ("25", "0"):
        parser.error("Use ROS_DOMAIN_ID=25 ROS_LOCALHOST_ONLY=0 for authorized read-only capture")

    from cv_bridge import CvBridge
    import rclpy
    from rclpy.duration import Duration
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from sensor_msgs.msg import CameraInfo, Image, JointState
    from tf2_ros import Buffer, TransformListener

    def stamp(message):
        return message.header.stamp.sec * 10**9 + message.header.stamp.nanosec

    rclpy.init()
    node = rclpy.create_node("y2m_handeye_static_readonly",
                             enable_rosout=False, start_parameter_services=False)
    buffer = Buffer(cache_time=Duration(seconds=15))
    listener = TransformListener(buffer, node)
    bridge = CvBridge()
    frames, infos, joints = [], {}, []
    ready_at = time.monotonic() + 2.

    def receive_image(message):
        t = stamp(message)
        if (time.monotonic() < ready_at or len(frames) >= 3
                or (message.width, message.height) != (640, 480)
                or abs(time.time_ns() - t) > 1e9
                or (frames and t - frames[-1][0] < 600_000_000)):
            return
        frames.append((t, message.header.frame_id,
                       bridge.imgmsg_to_cv2(message, "bgr8")))

    def receive_info(message):
        infos[stamp(message)] = dict(
            frame_id=message.header.frame_id, width=message.width, height=message.height,
            K=list(message.k), D=list(message.d), distortion_model=message.distortion_model,
        )
        if len(infos) > 300:
            del infos[min(infos)]

    def receive_joints(message):
        if time.monotonic() >= ready_at:
            joints.append(dict(stamp_ns=stamp(message), names=list(message.name),
                               positions=list(message.position)))

    node.create_subscription(Image, IMAGE_TOPIC, receive_image, qos_profile_sensor_data)
    node.create_subscription(CameraInfo, INFO_TOPIC, receive_info, qos_profile_sensor_data)
    node.create_subscription(JointState, "/joint_states", receive_joints, qos_profile_sensor_data)
    try:
        deadline = time.monotonic() + 12.
        last_frame_at = None
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.05)
            if len(frames) == 3:
                if last_frame_at is None:
                    last_frame_at = time.monotonic()
                if time.monotonic() - last_frame_at > 1.:
                    break
        report = dict(
            read_only=True, execution_requested=False, calibration_complete=False,
            distinct_robot_poses=1, inner_corners=list(PATTERN), square_size_m=args.square_m,
            setup_confirmation="User confirmed physical print scale and rigid mounting",
            image_topic=IMAGE_TOPIC, info_topic=INFO_TOPIC,
            base_frame="base_link", wrist_frame=WRIST,
            solver_ready=False, blockers=[], frames=[], joint_samples=joints,
        )
        if len(frames) != 3:
            report["blockers"].append(f"Only {len(frames)} of 3 fresh images received")
        args.output.mkdir(parents=True)
        for i, (t, frame_id, image) in enumerate(frames, 1):
            row = dict(image=f"head_{i:02}.png", stamp_ns=t, image_frame=frame_id,
                       transforms={})
            if not cv2.imwrite(str(args.output / row["image"]), image):
                raise RuntimeError("Could not save original image")
            info = infos.get(t)
            row["camera_info"] = info
            if info is None or info["frame_id"] != frame_id:
                report["blockers"].append(f"Image {i}: missing exact matching CameraInfo")
            else:
                K = np.array(info["K"]).reshape(3, 3)
                D = np.array(info["D"])
                row["board"], overlay = board_estimates(image, K, D, args.square_m)
                if not cv2.imwrite(str(args.output / f"head_{i:02}_corners.png"), overlay):
                    raise RuntimeError("Could not save corner image")
                valid = [c for c in row["board"]["candidates"]
                         if c["all_points_in_front"] and c["reprojection_rms_px"] <= 1.]
                if not valid:
                    report["blockers"].append(f"Image {i}: no valid board pose within 1 px RMS")
            for source in (WRIST, "camera_link"):
                try:
                    value = buffer.lookup_transform("base_link", source, Time(nanoseconds=t))
                    p, q = value.transform.translation, value.transform.rotation
                    row["transforms"][source] = dict(
                        stamp_ns=stamp(value), translation_m=[p.x, p.y, p.z],
                        quaternion_xyzw=[q.x, q.y, q.z, q.w],
                    )
                except Exception as error:
                    row["transforms"][source] = dict(error=str(error))
                    report["blockers"].append(f"Image {i}: missing time-matched TF for {source}")
            report["frames"].append(row)

        spans = {}
        positions = []
        required = ([f"{side}_tl_robot_joint{i}" for side in ("left", "right")
                     for i in range(1, 8)] + ["torso_lift_joint", "head_joint1", "head_joint2"])
        for sample in joints:
            if len(sample["names"]) == len(sample["positions"]):
                values = dict(zip(sample["names"], sample["positions"]))
                if all(k in values and math.isfinite(values[k]) for k in required):
                    positions.append(values)
        if len(positions) < 3:
            report["blockers"].append("Insufficient full joint snapshots for static check")
        else:
            for name in required:
                span = max(p[name] for p in positions) - min(p[name] for p in positions)
                spans[name] = span
                tolerance = (.001 if name == "torso_lift_joint" else
                             math.radians(.5 if name.startswith("head_") else .1))
                if span > tolerance:
                    report["blockers"].append(f"Static sampling span exceeded: {name}")
        report["joint_peak_to_peak_si"] = spans
        report["stationary_reference_usable"] = not report["blockers"]
        report["solver_blockers"] = [
            "Only one robot pose; multiple sufficiently different orientations are required",
            "Physical board origin and axis consistency across poses not yet reviewed",
            "Planar PnP candidates require cross-pose consistency review",
        ]
        with (args.output / "sample.json").open("x") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
        print(json.dumps(dict(
            output=str(args.output / "sample.json"),
            stationary_reference_usable=report["stationary_reference_usable"],
            blockers=report["blockers"], solver_ready=False,
            frames=[dict(image=row["image"],
                         board=row.get("board", {}).get("detected", False),
                         rms_px=[c["reprojection_rms_px"]
                                 for c in row.get("board", {}).get("candidates", [])])
                    for row in report["frames"]],
        ), indent=2))
        if report["blockers"]:
            raise SystemExit(2)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
