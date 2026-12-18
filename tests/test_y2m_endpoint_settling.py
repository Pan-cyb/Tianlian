"""Fresh endpoint convergence, with no ROS or motion."""

from copy import deepcopy
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ros2_ws/tools"))
from y2m_endpoint_settling import START_TOLERANCE_RAD, wait_for_settled_endpoint


class Feed:
    def __init__(self, frames):
        self.now = 0.
        self.frames = list(frames)
        self.latest = None

    def spin(self, timeout):
        self.now += timeout
        while self.frames and self.frames[0][0] <= self.now+1e-9:
            at, stamp, error = self.frames.pop(0)
            self.latest = dict(stamp_ns=stamp, received_monotonic_s=self.now,
                               positions={"joint": error})

    def wait(self, **options):
        return wait_for_settled_endpoint(
            self.spin, lambda: self.latest, {"joint": 0.},
            clock=lambda: self.now, timeout=.5, **options)


class EndpointTests(unittest.TestCase):
    def test_converges_before_success_not_at_early_action_result(self):
        feed = Feed([(0., 1, .0144), (.04, 2, .006),
                     (.08, 3, .0001), (.14, 4, .00012), (.20, 5, .00011)])
        report = feed.wait()
        self.assertEqual(report["settled_stamp_ns"], 5)
        self.assertLess(report["endpoint_joint_error_rad"], START_TOLERANCE_RAD)
        self.assertGreaterEqual(report["elapsed_s"], .20-1e-9)

    def test_repeated_frames_cannot_claim_stationarity(self):
        feed = Feed([(0., 1, .0001), (.08, 1, .0001), (.20, 1, .0001)])
        with self.assertRaisesRegex(RuntimeError, "Endpoint not settled"):
            feed.wait()

    def test_stale_and_out_of_order_frames_cannot_finish(self):
        feed = Feed([(0., 3, .0001), (.08, 2, .0001), (.16, 1, .0001)])
        with self.assertRaisesRegex(RuntimeError, "Endpoint not settled"):
            feed.wait(max_age_s=.02)

    def test_continuous_drift_and_outside_tolerance_stop(self):
        for offsets in ([.004]*10, [i*.0002 for i in range(10)]):
            feed = Feed([(i*.04, i+1, q) for i, q in enumerate(offsets)])
            with self.assertRaisesRegex(RuntimeError, "Endpoint not settled"):
                feed.wait()

    def test_health_fault_is_not_masked(self):
        feed = Feed([])
        def fault():
            raise RuntimeError("jaw fault")
        with self.assertRaisesRegex(RuntimeError, "jaw fault"):
            feed.wait(check_health=fault)
        self.assertEqual(feed.now, 0.)

    def test_nonfinite_frame_resets_window(self):
        feed = Feed([(0., 1, .0001), (.06, 2, float("nan")),
                     (.10, 3, .0001), (.16, 4, .0001), (.22, 5, .0001)])
        self.assertEqual(feed.wait()["settled_stamp_ns"], 5)
        self.assertEqual(START_TOLERANCE_RAD, math.radians(.2))

    def test_captured_handoff_now_requires_real_convergence(self):
        root = Path(__file__).resolve().parents[1]
        path = root / "outputs/y2m_full_cycle_20261211_184202"
        if not path.exists():
            self.skipTest("Captured handoff unavailable")
        import json
        state = json.loads((path / "withdrawal/initialize_plan/endpoint_state.json").read_text())
        js = state["joint_state"]
        expected = {n: q for n, q in zip(js["name"], js["position"])
                    if n.startswith("right_")}
        execution = json.loads((path / "withdrawal/initialize_execution/execution.json").read_text())
        early = execution["joint_samples"][-1]["positions"]
        settled = json.loads((path / "right_park_execution/execution.json").read_text()
                             )["joint_samples"][-1]["positions"]
        self.assertGreater(max(abs(early[n]-q) for n, q in expected.items()),
                           START_TOLERANCE_RAD)
        self.assertLess(max(abs(settled[n]-q) for n, q in expected.items()),
                        START_TOLERANCE_RAD)

