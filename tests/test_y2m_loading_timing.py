"""Offline timing comparisons never include failed cycles in success means."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ros2_ws/tools"))
from compare_y2m_loading_runs import (
    BASELINE_STAGES, OPTIMIZED_STAGES, PARALLEL_STAGES, compare_runs,
)


class LoadingTimingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def write(self, path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))

    def run_log(self, name, stages, total, complete=True):
        path = self.root / name
        self.write(path / "config.json", {"fixture_offset_base_m": [-.02, -.015, 0.]})
        self.write(path / "locate/target.json", {"vision_point_m": [1., 0., .8],
                                               "yaw_base_deg": 0.})
        events = stages if complete else stages[:1]
        self.write(path / "workflow.json", dict(
            status="complete" if complete else "stopped", stage=stages[-1],
            events=[dict(stage=stage, elapsed_s=total/len(events)) for stage in events]))
        if complete:
            names = (("hover", "descend_120mm", "fixture_above", "fixture_seat")
                     if stages == BASELINE_STAGES else ("pick", "place"))
            for stage in names:
                self.write(path / f"{stage}_execution/execution.json",
                           dict(outcome="action_succeeded_endpoint_matched", action_status=4,
                                moveit_error_code=1, duration_s=.5))
            self.write(path / "release/release.json", dict(release_confirmed=True))
        return path

    def test_failures_count_but_do_not_reduce_success_mean(self):
        baseline = self.run_log("baseline", BASELINE_STAGES, 30.)
        successful = self.run_log("new", OPTIMIZED_STAGES, 20.)
        failure = self.run_log("failed", OPTIMIZED_STAGES, 2., complete=False)
        report = compare_runs(baseline, [successful, failure])
        self.assertEqual(report["summary"]["attempts"], 2)
        self.assertEqual(report["summary"]["stopped"], 1)
        self.assertEqual(report["summary"]["mean_s"], 20.)
        self.assertAlmostEqual(report["summary"]["mean_reduction_percent"], 100./3.)
        self.assertIsNone(report["candidates"][1]["stage_accounted_total_s"])
        self.assertIsNone(report["candidates"][1]["reduction_percent"])

    def test_completion_requires_execution_and_release_evidence(self):
        baseline = self.run_log("baseline", BASELINE_STAGES, 30.)
        candidate = self.run_log("new", OPTIMIZED_STAGES, 20.)
        self.write(candidate / "release/release.json", dict(release_confirmed=False))
        with self.assertRaisesRegex(ValueError, "Release"):
            compare_runs(baseline, [candidate])

    def test_pin_source_hashes_and_flag_config_changes(self):
        baseline = self.run_log("baseline", BASELINE_STAGES, 30.)
        candidate = self.run_log("new", OPTIMIZED_STAGES, 20.)
        self.write(candidate / "config.json", {"fixture_offset_base_m": [0., 0., 0.]})
        result = compare_runs(baseline, [candidate])
        self.assertFalse(result["candidates"][0]["config_matches_baseline"])
        self.assertEqual(len(result["baseline"]["source_sha256"]["workflow.json"]), 64)

    def test_parallel_background_time_is_not_double_counted(self):
        baseline = self.run_log("baseline", OPTIMIZED_STAGES, 20.)
        candidate = self.run_log("parallel", PARALLEL_STAGES, 16.)
        self.write(candidate / "background_place.json", dict(
            status="complete", started_monotonic_s=10., finished_monotonic_s=15.))
        workflow = json.loads((candidate / "workflow.json").read_text())
        workflow.update(mode="parallel", elapsed_s=16.1)
        for event, begin, end in zip(workflow["events"][2:4], (11., 14.), (14., 16.)):
            event.update(started_monotonic_s=begin, finished_monotonic_s=end)
        self.write(candidate / "workflow.json", workflow)
        report = compare_runs(baseline, [candidate])
        row = report["candidates"][0]
        self.assertAlmostEqual(row["stage_accounted_total_s"], 16.)
        self.assertEqual(row["wall_cycle_s"], 16.1)
        self.assertEqual(row["planning_pick_close_overlap_s"], 4.)
        self.assertEqual(row["mode"], "parallel")

    def test_return_is_checked_but_excluded_from_old_loading_timing_scope(self):
        baseline = self.run_log("baseline", OPTIMIZED_STAGES, 20.)
        candidate = self.run_log("with_return", PARALLEL_STAGES, 16.)
        workflow = json.loads((candidate / "workflow.json").read_text())
        workflow.update(scope="automatic_loading_and_initialize",
                        loading_elapsed_s=16.1, elapsed_s=19.1)
        workflow["events"].append(dict(stage="initialize", elapsed_s=3.))
        self.write(candidate / "workflow.json", workflow)
        execution = candidate / "initialize_execution/execution.json"
        self.write(execution, dict(outcome="action_succeeded_endpoint_matched",
                                   action_status=4, moveit_error_code=1, duration_s=1.))
        row = compare_runs(baseline, [candidate])["candidates"][0]
        self.assertAlmostEqual(row["stage_accounted_total_s"], 16.)
        self.assertAlmostEqual(row["full_stage_accounted_total_s"], 19.)
        self.assertEqual(row["post_release_initialize_s"], 3.)
        self.assertEqual(row["loading_wall_s"], 16.1)
        self.assertEqual(row["wall_cycle_s"], 19.1)
        self.assertEqual(row["planned_motion_sum_s"], 1.)
        self.write(execution, dict(outcome="stopped", action_status=6, moveit_error_code=-1))
        with self.assertRaisesRegex(ValueError, "Motion did not succeed"):
            compare_runs(baseline, [candidate])


if __name__ == "__main__":
    unittest.main()
