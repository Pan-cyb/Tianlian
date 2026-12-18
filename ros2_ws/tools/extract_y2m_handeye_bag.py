"""Extract stationary hand-eye references from a saved SQLite bag, without ROS nodes."""

import argparse
import json
from pathlib import Path
import sqlite3

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from capture_y2m_handeye import board_estimates, IMAGE_TOPIC, INFO_TOPIC, WRIST


ARM_NAMES = [f"{side}_tl_robot_joint{i}" for side in ("left", "right") for i in range(1, 8)]
JOINT_NAMES = ARM_NAMES + ["torso_lift_joint", "head_joint1", "head_joint2"]


def stationary_intervals(times, positions, half_window_ns=600_000_000):
    """Return contiguous valid image-centre intervals with joint coverage on both sides."""
    if len(times) < 3 or np.any(np.diff(times) <= 0) or not np.isfinite(positions).all():
        raise ValueError("Need finite joints with strictly increasing timestamps")
    if positions.shape != (len(times), len(JOINT_NAMES)):
        raise ValueError("Joint shape differs from full robot contract")
    limits = np.r_[np.full(14, np.radians(.1)), .001, np.radians(.5), np.radians(.5)]
    mask = np.zeros(len(times), dtype=bool)
    for index, t in enumerate(times):
        lo = np.searchsorted(times, t - half_window_ns)
        hi = np.searchsorted(times, t + half_window_ns, side="right")
        covered = (t - times[lo] >= half_window_ns - 50_000_000
                   and times[hi-1] - t >= half_window_ns - 50_000_000
                   and np.max(np.diff(times[lo:hi]), initial=0) <= 100_000_000)
        mask[index] = covered and np.all(np.ptp(positions[lo:hi], axis=0) <= limits)
    intervals = []
    for index, valid in enumerate(mask):
        if valid and (index == 0 or not mask[index-1]):
            start = index
        if valid and (index == len(mask)-1 or not mask[index+1]):
            intervals.append((int(times[start]), int(times[index])))
    return intervals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    files = list(args.bag.glob("*.db3"))
    if len(files) != 1:
        parser.error("Expected one completed SQLite3 bag file")

    from cv_bridge import CvBridge
    from rclpy.duration import Duration
    from rclpy.serialization import deserialize_message
    from rclpy.time import Time
    from sensor_msgs.msg import CameraInfo, Image, JointState
    from tf2_msgs.msg import TFMessage
    from tf2_py import BufferCore

    def stamp(message):
        return message.header.stamp.sec * 10**9 + message.header.stamp.nanosec

    database = sqlite3.connect(files[0].resolve().as_uri() + "?mode=ro", uri=True)
    try:
        integrity = database.execute("PRAGMA quick_check").fetchone()[0]
        if integrity != "ok":
            raise ValueError(f"SQLite integrity: {integrity}")
        topics = {name: (identifier, typ) for identifier, name, typ in
                  database.execute("SELECT id,name,type FROM topics")}
        expected = {
            IMAGE_TOPIC: "sensor_msgs/msg/Image", INFO_TOPIC: "sensor_msgs/msg/CameraInfo",
            "/joint_states": "sensor_msgs/msg/JointState",
            "/tf": "tf2_msgs/msg/TFMessage", "/tf_static": "tf2_msgs/msg/TFMessage",
        }
        for name, typ in expected.items():
            if name not in topics or topics[name][1] != typ:
                raise ValueError(f"Missing required topic/type: {name}")

        def messages(topic, typ):
            for message_id, recorded, data in database.execute(
                    "SELECT id,timestamp,data FROM messages WHERE topic_id=? ORDER BY timestamp",
                    (topics[topic][0],)):
                yield message_id, recorded, deserialize_message(data, typ)

        count = {name: database.execute(
            "SELECT count(*) FROM messages WHERE topic_id=?", (identifier,)).fetchone()[0]
                 for name, (identifier, _) in topics.items()}
        joints = []
        for _, _, message in messages("/joint_states", JointState):
            if len(message.name) != len(message.position):
                raise ValueError("Invalid joint message")
            values = dict(zip(message.name, message.position))
            if not all(name in values for name in JOINT_NAMES):
                raise ValueError("Full joint snapshot missing")
            joints.append(dict(stamp_ns=stamp(message), names=list(message.name),
                               positions=list(message.position)))
        joints.sort(key=lambda row: row["stamp_ns"])
        times = np.array([row["stamp_ns"] for row in joints], dtype=np.int64)
        positions = np.array([[dict(zip(row["names"], row["positions"]))[name]
                               for name in JOINT_NAMES] for row in joints])
        intervals = stationary_intervals(times, positions)
        infos = {stamp(m): m for _, _, m in messages(INFO_TOPIC, CameraInfo)}
        buffer = BufferCore(Duration(seconds=float((times[-1] - times[0]) / 1e9 + 30)))
        for topic in ("/tf_static", "/tf"):
            for _, _, message in messages(topic, TFMessage):
                for item in message.transforms:
                    if topic == "/tf_static":
                        buffer.set_transform_static(item, "saved_bag")
                    else:
                        buffer.set_transform(item, "saved_bag")
        args.output.mkdir(parents=True)
        report = dict(
            offline_only=True, execution_requested=False, source_bag=str(args.bag.resolve()),
            database_size_bytes=files[0].stat().st_size, integrity=integrity, counts=count,
            stationary_half_window_s=.6, arm_joint_peak_to_peak_limit_deg=.1,
            stationary_intervals_s=[[(a-times[0])/1e9, (b-times[0])/1e9] for a, b in intervals],
            exported=[], rejected=[], image_sync_rejections=0,
        )
        # Keep three nearest timestamps to the centre of each stationary interval.
        targets = [int((a + b) // 2) for a, b in intervals]
        selected = [[] for _ in intervals]
        for mid, recorded, image in messages(IMAGE_TOPIC, Image):
            t = stamp(image)
            for i, ((a, b), centre) in enumerate(zip(intervals, targets)):
                if a <= t <= b and t in infos and abs(recorded - t) < 2e9:
                    selected[i].append((abs(t-centre), mid, recorded, t))
                elif a <= t <= b:
                    report["image_sync_rejections"] += 1
        bridge = CvBridge()
        accepted_poses = []
        for index, choices in enumerate(selected, 1):
            chosen = sorted(sorted(choices)[:3], key=lambda row: row[3])
            if not chosen:
                report["rejected"].append(dict(interval=index, reason="No time-matched static images"))
                continue
            frames, overlays, images = [], [], []
            blockers = []
            for _, message_id, recorded, t in chosen:
                data = database.execute("SELECT data FROM messages WHERE id=?", (message_id,)).fetchone()[0]
                message = deserialize_message(data, Image)
                info = infos[t]
                if ((message.width, message.height) != (640, 480)
                        or info.header.frame_id != message.header.frame_id):
                    blockers.append("Image/info frame or resolution mismatch")
                    continue
                image = bridge.imgmsg_to_cv2(message, "bgr8")
                K, D = np.array(info.k).reshape(3, 3), np.array(info.d)
                board, overlay = board_estimates(image, K, D, .01)
                row = dict(stamp_ns=t, image_frame=message.header.frame_id,
                           bag_message_id=message_id, recorded_stamp_ns=recorded, board=board,
                           camera_info=dict(frame_id=info.header.frame_id, width=info.width,
                                            height=info.height, K=list(info.k), D=list(info.d),
                                            distortion_model=info.distortion_model), transforms={})
                if not any(c["all_points_in_front"] and c["reprojection_rms_px"] <= 1.
                           for c in board["candidates"]):
                    blockers.append("Board detection/PnP failed")
                for source in (WRIST, "camera_link"):
                    try:
                        item = buffer.lookup_transform_core("base_link", source, Time(nanoseconds=t))
                        p, q = item.transform.translation, item.transform.rotation
                        row["transforms"][source] = dict(
                            stamp_ns=stamp(item), translation_m=[p.x, p.y, p.z],
                            quaternion_xyzw=[q.x, q.y, q.z, q.w])
                        if stamp(item) != t:
                            blockers.append("TF image time mismatch")
                    except Exception as error:
                        blockers.append(f"TF {source}: {error}")
                frames.append(row)
                images.append(image)
                overlays.append(overlay)
            if blockers:
                report["rejected"].append(dict(interval=index, reasons=sorted(set(blockers))))
                continue
            g = frames[0]["transforms"][WRIST]
            translation = np.array(g["translation_m"])
            rotation = Rotation.from_quat(g["quaternion_xyzw"])
            if any(np.linalg.norm(translation - p) < .01
                   and (r.inv() * rotation).magnitude() < np.radians(3)
                   for p, r in accepted_poses):
                report["rejected"].append(dict(interval=index, reason="Duplicate within 10 mm and 3 deg"))
                continue
            accepted_poses.append((translation, rotation))
            folder = args.output / f"pose_{100 + index:03}"
            folder.mkdir()
            for i, (row, image, overlay) in enumerate(zip(frames, images, overlays), 1):
                row["image"] = f"head_{i:02}.png"
                assert cv2.imwrite(str(folder / row["image"]), image)
                assert cv2.imwrite(str(folder / f"head_{i:02}_corners.png"), overlay)
            lo, hi = times.searchsorted([frames[0]["stamp_ns"] - 600_000_000,
                                        frames[-1]["stamp_ns"] + 600_000_000])
            sample = dict(
                read_only=True, offline_bag_extraction=True, execution_requested=False,
                calibration_complete=False, distinct_robot_poses=1,
                inner_corners=[5, 4], square_size_m=.01, base_frame="base_link",
                wrist_frame=WRIST, image_topic=IMAGE_TOPIC, info_topic=INFO_TOPIC,
                stationary_reference_usable=True, solver_ready=False, blockers=[],
                frames=frames, joint_samples=joints[lo:hi+1],
                source_bag=str(args.bag.resolve()), stationary_interval_index=index,
                solver_blockers=["Raw corner order and independent validation require review"],
            )
            with (folder / "sample.json").open("x") as stream:
                json.dump(sample, stream, indent=2, allow_nan=False)
                stream.write("\n")
            report["exported"].append(dict(
                pose_id=folder.name, interval=index, frames=len(frames),
                relative_t_s=[(r["stamp_ns"]-times[0])/1e9 for r in frames],
                best_rms_px=[r["board"]["candidates"][0]["reprojection_rms_px"] for r in frames]))
        with (args.output / "extraction.json").open("x") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
        print(json.dumps(report, indent=2))
    finally:
        database.close()


if __name__ == "__main__":
    main()
