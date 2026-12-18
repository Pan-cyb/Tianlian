"""Gripper diagnostics timing is separate from high-rate arm feedback."""

import unittest
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ros2_ws/tools"))
from y2m_gripper_feedback import (
    diagnostic_level, feedback_problem, wait_for_feedback, opening_matches, jaw_is_open,
    confirm_uncommanded_open,
)


class GripperFeedbackTests(unittest.TestCase):
    def test_full_open_latched_status_four_is_accepted(self):
        for status in ("1", "4"):
            self.assertTrue(jaw_is_open(dict(
                openlen="1000", status=status, error_code="0",
                follow="ok", follow_target="1000")))

    def test_full_open_does_not_hide_fault_or_closing_command(self):
        values = dict(openlen="1000", status="4", error_code="0",
                      follow="ok", follow_target="1000")
        for change in (dict(error_code="1"), dict(follow="stalled"),
                       dict(follow_target="400"), dict(openlen="400"), dict(status="2")):
            self.assertFalse(jaw_is_open(values | change))

    def test_uncommanded_startup_accepts_observed_full_open_statuses(self):
        values = dict(openlen="1000", status="1", error_code="0",
                      follow="ok", follow_target="-1")
        self.assertTrue(jaw_is_open(values))
        self.assertTrue(jaw_is_open(values | dict(status="4")))
        self.assertFalse(jaw_is_open(values | dict(status="4", follow=None)))
        for change in (dict(status="2"), dict(openlen="400"),
                       dict(error_code="1"), dict(follow="stalled"),
                       dict(follow_target="400"), dict(follow_target="-2")):
            self.assertFalse(jaw_is_open(values | change))

    def test_uncommanded_status_four_needs_three_distinct_full_open_samples(self):
        now = [0.]
        sample = dict(stamp_ns=1, received_monotonic_s=0., level=0,
                      values=dict(openlen="1000", status="4", error_code="0",
                                  follow="ok", follow_target="-1"))
        def spin(duration):
            now[0] += duration
            sample.update(stamp_ns=1+int((now[0]+1e-8)/.5), received_monotonic_s=now[0])
        confirm_uncommanded_open(spin, lambda: sample, clock=lambda: now[0])
        self.assertGreaterEqual(now[0], .999)
        self.assertLess(now[0], 1.1)

    def test_uncommanded_confirmation_rejects_duplicates_and_closing(self):
        for closing in (False, True):
            now = [0.]
            sample = dict(stamp_ns=1, received_monotonic_s=0., level=0,
                          values=dict(openlen="1000", status="4", error_code="0",
                                      follow="ok", follow_target="-1"))
            def spin(duration):
                now[0] += duration
                sample["received_monotonic_s"] = now[0]
                if closing:
                    sample["values"]["follow_target"] = "400"
            with self.assertRaises(RuntimeError):
                confirm_uncommanded_open(spin, lambda: sample, timeout_s=.6,
                                         clock=lambda: now[0])

    def test_saved_status_four_startup_replays_without_motion(self):
        path = (Path(__file__).resolve().parents[1] /
                "outputs/y2m_full_cycle_20261211_165818/loading/pick_execution/execution.json")
        if not path.exists():
            self.skipTest("Saved status4 startup feedback unavailable")
        report = json.loads(path.read_text())
        self.assertFalse(report["execution_requested"])
        self.assertEqual(report["jaw_samples"][0]["values"]["follow_target"], "-1")
        self.assertTrue(jaw_is_open(report["jaw_samples"][0]["values"]))

    def test_saved_startup_failure_frame_passes_without_hardware(self):
        file = (Path(__file__).resolve().parents[1] /
                "outputs/y2m_loading_20261210_140034/pick_execution/execution.json")
        if not file.exists():
            self.skipTest("Saved startup feedback is not available")
        report = json.loads(file.read_text())
        self.assertFalse(report["execution_requested"])
        self.assertTrue(report["jaw_samples"])
        for sample in report["jaw_samples"]:
            self.assertIsNone(feedback_problem(
                sample["values"], sample["received_monotonic_s"],
                sample["received_monotonic_s"], sample["level"]))
            self.assertTrue(jaw_is_open(sample["values"]))

    def test_normal_two_hz_jitter_is_not_stale(self):
        for age in (.499, .5007, .6, 1.0, 1.49):
            self.assertIsNone(feedback_problem({"error_code": "0"}, 10., 10.+age))

    def test_missing_and_stopped_stream_are_rejected(self):
        self.assertIn("No right-jaw", feedback_problem({}, None, 10.))
        self.assertIn("stale", feedback_problem({"error_code": "0"}, 10., 11.51))

    def test_driver_stale_or_fault_never_passes_on_fresh_message(self):
        self.assertIn("unhealthy", feedback_problem({"error_code": "0"}, 10., 10.1, b"\x03"))
        self.assertIn("unhealthy", feedback_problem({"error_code": "0"}, 10., 10.1, 2))
        self.assertIn("fault", feedback_problem({"error_code": "1"}, 10., 10.1))

    def test_ros_byte_levels_normalized(self):
        self.assertEqual(diagnostic_level(b"\x00"), 0)
        self.assertEqual(diagnostic_level(b"\x03"), 3)
        self.assertEqual(diagnostic_level(1), 1)

    def test_wait_returns_as_soon_as_feedback_arrives(self):
        elapsed = [0.]
        def spin(duration):
            elapsed[0] += duration
        self.assertTrue(wait_for_feedback(spin, lambda: elapsed[0] >= .1,
                                          clock=lambda: elapsed[0]))
        self.assertLess(elapsed[0], .2)
        self.assertFalse(wait_for_feedback(spin, lambda: False, timeout_s=.2,
                                           clock=lambda: elapsed[0]))
        self.assertLess(elapsed[0], .31)

    def test_opening_tolerance_does_not_admit_large_or_invalid_error(self):
        for opening in ("398", "399", "400", "401", "402"):
            self.assertTrue(opening_matches({"openlen": opening}, 400))
        for opening in ("397", "403", "nan", "1001", "-1"):
            self.assertFalse(opening_matches({"openlen": opening}, 400))


if __name__ == "__main__":
    unittest.main()
