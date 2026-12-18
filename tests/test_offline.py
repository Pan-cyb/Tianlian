import tempfile
import unittest
from pathlib import Path

import numpy as np

from cycle_timing import summarize
from dmp_demo import compare, errors, motion_stats, read_pose_csv, synthetic_pose, write_pose_csv


class DmpTest(unittest.TestCase):
    def test_same_duration_and_compressed(self):
        samples = synthetic_pose()
        ref, original = compare(samples, 1, 50, 0.1)
        baseline, faster = compare(samples, 0.7, 50, 0.1)
        self.assertAlmostEqual(faster[-1, 0], 2.24)
        self.assertLess(errors(ref, original)["rmse_position_mm"], 4)
        self.assertLess(errors(baseline, faster)["final_position_mm"], 1)
        self.assertLess(errors(baseline, faster)["max_orientation_deg"], 0.1)
        np.testing.assert_allclose(np.linalg.norm(faster[:, 4:], axis=1), 1, atol=1e-10)
        self.assertGreater(motion_stats(faster)["peak_sampled_tcp_speed_m_s"],
                           motion_stats(original)["peak_sampled_tcp_speed_m_s"])

    def test_quaternion_sign_and_bad_timestamps(self):
        samples = synthetic_pose()
        expected = compare(samples, 0.7, 50, 0.1)[1]
        samples[::2, 4:] *= -1
        replay = compare(samples, 0.7, 50, 0.1)[1]
        self.assertLess(errors(expected, replay)["max_orientation_deg"], 1e-8)
        samples[5, 0] = samples[4, 0]
        with self.assertRaisesRegex(ValueError, "timestamps"):
            compare(samples, 1, 50, 0.1)

    def test_csv_roundtrip(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "pose.csv"
            poses = synthetic_pose()
            write_pose_csv(path, poses)
            np.testing.assert_array_equal(poses, read_pose_csv(path))


class TimingTest(unittest.TestCase):
    def test_overlap_distinct_stages_and_failures(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "timing.csv"
            path.write_text(
                "variant,action,cycle_id,stage,start_s,end_s,outcome\n"
                "baseline,1,1,cycle,0,10,ok\n"
                "baseline,1,1,left_move,0,4,\n"
                "baseline,1,1,left_move,7,10,\n"
                "baseline,1,1,right_move,2,8,\n"
                "baseline,1,2,cycle,0,12,failed\n"
            )
            row, = summarize(path)
            self.assertEqual(row["success_rate"], 0.5)
            self.assertEqual(row["successful_cycle_time"]["median_s"], 10)
            self.assertEqual(row["successful_stage_times"]["left_move"]["median_s"], 7)
            self.assertEqual(row["successful_stage_times"]["right_move"]["median_s"], 6)
            path.write_text(path.read_text() + "baseline,1,1,left_move,3,5,\n")
            with self.assertRaisesRegex(ValueError, "overlapping spans"):
                summarize(path)
