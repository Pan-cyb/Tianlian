import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from geometry_msgs.msg import PoseStamped
from rclpy.serialization import serialize_message
from rosbag2_py import ConverterOptions, SequentialWriter, StorageOptions, TopicMetadata

from bag_to_pose_csv import read_segment


class BagTest(unittest.TestCase):
    def test_segment_and_metadata_from_saved_sqlite_bag(self):
        topic = "/recorded_pose"
        with tempfile.TemporaryDirectory() as root:
            bag = Path(root) / "fixture_bag"
            writer = SequentialWriter()
            writer.open(StorageOptions(uri=str(bag), storage_id="sqlite3"),
                        ConverterOptions("cdr", "cdr"))
            writer.create_topic(TopicMetadata(name=topic, type="geometry_msgs/msg/PoseStamped",
                                              serialization_format="cdr"))
            for i in range(20):
                msg = PoseStamped()
                msg.header.frame_id = "fixture"
                msg.header.stamp.sec = 10
                msg.header.stamp.nanosec = i * 20000000
                msg.pose.position.x = i / 100
                msg.pose.orientation.w = 1.0
                writer.write(topic, serialize_message(msg), 20000000000 + i * 25000000)
            writer.close()
            poses = read_segment(bag, "sqlite3", topic, "fixture", "header", 0.04, 0.21)
            self.assertEqual(len(poses), 9)
            self.assertEqual(poses[0], (0.0, 0.02, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0))
            self.assertAlmostEqual(poses[-1][0], 0.16)
            bag_time = read_segment(bag, "sqlite3", topic, "fixture", "bag", 0.05, 0.26)
            self.assertAlmostEqual(bag_time[-1][0], 0.20)
            with self.assertRaisesRegex(ValueError, "expected frame"):
                read_segment(bag, "sqlite3", topic, "wrong", "header", 0.04, 0.21)
            with self.assertRaisesRegex(ValueError, "expected a CDR"):
                read_segment(bag, "sqlite3", "/missing", "fixture", "header", 0.04, 0.21)

            output = Path(root) / "export"
            subprocess.run([
                sys.executable, "-B", "bag_to_pose_csv.py", str(bag), "--storage", "sqlite3",
                "--topic", topic, "--frame", "fixture", "--arm", "right",
                "--start", "0.04", "--stop", "0.21", "--out", str(output),
            ], check=True, capture_output=True, text=True)
            metadata = json.loads((output / "source.json").read_text())
            self.assertEqual((metadata["samples"], metadata["frame"], metadata["arm"]),
                             (9, "fixture", "right"))
            with (output / "pose.csv").open(newline="") as stream:
                rows = list(csv.reader(stream))
            self.assertEqual(rows[0], ["t_s", "x_m", "y_m", "z_m", "qx", "qy", "qz", "qw"])
            self.assertEqual(tuple(map(float, rows[1])), poses[0])
