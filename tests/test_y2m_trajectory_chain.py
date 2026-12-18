"""Chaining preserves timing without an inserted dwell or joint discontinuity."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ros2_ws/tools"))
from y2m_trajectory_chain import chain_trajectories, endpoint_state


def trajectory(start, end):
    return dict(joint_trajectory=dict(
        joint_names=[f"right_tl_robot_joint{i}" for i in range(1, 8)],
        points=[dict(positions=[q]*7, velocities=[0.]*7, accelerations=[.2]*7,
                     time_from_start=dict(sec=i, nanosec=0))
                for i, q in enumerate((start, end))]))


class ChainTests(unittest.TestCase):
    def test_join_has_no_dwell_or_duplicated_timestamp(self):
        first, second = trajectory(0., .1), trajectory(.1, .2)
        original = deepcopy(first)
        result = chain_trajectories(first, second)["joint_trajectory"]["points"]
        self.assertEqual([p["time_from_start"]["sec"] for p in result], [0, 1, 2])
        self.assertEqual([p["positions"][0] for p in result], [0., .1, .2])
        self.assertEqual(result[1]["velocities"], [0.]*7)
        self.assertEqual(result[1]["accelerations"], [0.]*7)
        self.assertEqual(first, original)

    def test_mismatched_endpoints_and_nonrest_junction_rejected(self):
        with self.assertRaisesRegex(ValueError, "endpoint"):
            chain_trajectories(trajectory(0., .1), trajectory(.11, .2))
        first = trajectory(0., .1)
        first["joint_trajectory"]["points"][-1]["velocities"] = [.1]*7
        with self.assertRaisesRegex(ValueError, "rest"):
            chain_trajectories(first, trajectory(.1, .2))

    def test_endpoint_changes_only_arm_not_other_joints(self):
        traj = trajectory(0., .1)
        names = ["head"] + traj["joint_trajectory"]["joint_names"]
        start = dict(joint_state=dict(name=names, position=[.4]+[0.]*7,
                                     velocity=[1.]*8, effort=[1.]*8))
        result = endpoint_state(start, traj)["joint_state"]
        self.assertEqual(result["position"], [.4]+[.1]*7)
        self.assertEqual(result["velocity"], [])
        self.assertEqual(start["joint_state"]["position"], [.4]+[0.]*7)


if __name__ == "__main__":
    unittest.main()
