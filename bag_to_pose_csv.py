"""Read a single PoseStamped topic from a saved ROS 2 bag without a ROS node."""

import argparse
import csv
import json
import math
from pathlib import Path

from geometry_msgs.msg import PoseStamped
from rclpy.serialization import deserialize_message
from rosbag2_py import (ConverterOptions, SequentialReader, StorageFilter, StorageOptions,
                       get_registered_readers)

POSE_COLUMNS = ("t_s", "x_m", "y_m", "z_m", "qx", "qy", "qz", "qw")


def read_segment(bag, storage, topic, frame, time_source, start, stop):
    if storage not in get_registered_readers():
        raise ValueError(f"ROS bag storage reader {storage!r} is not installed")
    reader = SequentialReader()
    reader.open(StorageOptions(uri=str(bag), storage_id=storage), ConverterOptions("", ""))
    topics = {item.name: item for item in reader.get_all_topics_and_types()}
    meta = topics.get(topic)
    if not meta or meta.type != "geometry_msgs/msg/PoseStamped" or meta.serialization_format != "cdr":
        raise ValueError(f"{topic}: expected a CDR geometry_msgs/msg/PoseStamped topic")
    reader.set_filter(StorageFilter(topics=[topic]))
    origin = previous = None
    rows = []
    while reader.has_next():
        _, data, recorded_ns = reader.read_next()
        msg = deserialize_message(data, PoseStamped)
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        ns = stamp if time_source == "header" else recorded_ns
        if ns <= 0 or (previous is not None and ns <= previous):
            raise ValueError(f"{time_source} timestamps must be nonzero and strictly increasing")
        origin = ns if origin is None else origin
        previous = ns
        t = (ns - origin) / 1e9
        if not start <= t <= stop:
            continue
        if msg.header.frame_id != frame:
            raise ValueError(f"expected frame {frame!r}, got {msg.header.frame_id!r}")
        p, q = msg.pose.position, msg.pose.orientation
        sample = (p.x, p.y, p.z, q.x, q.y, q.z, q.w)
        if not all(map(math.isfinite, sample)) or abs(math.hypot(*sample[3:]) - 1) > 1e-3:
            raise ValueError("non-finite pose or non-unit quaternion in selected segment")
        rows.append((t, *sample))
    if len(rows) < 8:
        raise ValueError("selected interval contains fewer than 8 poses")
    t0 = rows[0][0]
    return [(t - t0, *pose) for t, *pose in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path)
    parser.add_argument("--topic", required=True)
    parser.add_argument("--frame", required=True)
    parser.add_argument("--arm", choices=("left", "right"), required=True)
    parser.add_argument("--storage", required=True, choices=("sqlite3", "mcap"))
    parser.add_argument("--time-source", choices=("header", "bag"), default="header")
    parser.add_argument("--start", type=float, required=True, help="seconds from first pose")
    parser.add_argument("--stop", type=float, required=True, help="seconds from first pose")
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    args = parser.parse_args()
    if not args.bag.exists() or not args.frame.strip():
        parser.error("bag must exist and frame must be nonempty")
    if not (math.isfinite(args.stop) and 0 <= args.start < args.stop):
        parser.error("expected finite 0 <= start < stop")
    try:
        rows = read_segment(args.bag, args.storage, args.topic, args.frame, args.time_source,
                            args.start, args.stop)
        args.out.mkdir(parents=True, exist_ok=False)
        with (args.out / "pose.csv").open("x", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(POSE_COLUMNS)
            writer.writerows(rows)
        details = vars(args) | {"bag": str(args.bag.resolve()), "out": str(args.out.resolve()),
                                "samples": len(rows), "actual_duration_s": rows[-1][0]}
        (args.out / "source.json").write_text(json.dumps(details, indent=2) + "\n")
        print(f"Exported {len(rows)} poses to {args.out / 'pose.csv'}")
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
