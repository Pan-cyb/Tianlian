"""Real child-process lifecycle checks without ROS or device commands."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parents[1] / "ros2_ws/tools"
sys.path.insert(0, str(TOOLS))
from run_y2m_loading import save
from y2m_background_plan import BackgroundPlacePlan


class BackgroundPlanTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name)
        save(self.output / "config.json", {})
        self.popen = subprocess.Popen

    def launch(self, code):
        def start(argv, **kwargs):
            return self.popen(
                [sys.executable, "-B", "-c", code, str(self.output)],
                env=os.environ | {"PYTHONPATH": str(TOOLS)}, **kwargs)
        with patch("y2m_background_plan.subprocess.Popen", side_effect=start):
            return BackgroundPlacePlan(self.output)

    def test_child_entry_reports_completion_and_uses_own_process(self):
        job = self.launch("""
import os
import sys
import run_y2m_loading as loading
loading.LoadingRun.prepare_place = lambda self: loading.save(
    self.output / "child_evidence.json", {"pid": os.getpid()})
loading.LoadingRun.prepare_return = lambda self: None
from y2m_background_plan import main
sys.argv = ["worker", "--run", sys.argv[1]]
main()
""")
        try:
            report = job.wait(timeout=5.)
            self.assertEqual(report["status"], "complete")
            self.assertTrue(report["planning_only"])
            self.assertFalse(report["execution_requested"])
            self.assertGreaterEqual(report["finished_monotonic_s"],
                                    report["started_monotonic_s"])
            self.assertNotEqual(job.process.pid, os.getpid())
            self.assertEqual(job.wait(timeout=5., stage="return")["status"], "complete")
        finally:
            job.close()
        self.assertTrue(job.log.closed)

    def test_failed_child_does_not_return_ready_report(self):
        job = self.launch("raise SystemExit(7)")
        try:
            with self.assertRaisesRegex(RuntimeError, "failed \\(7\\)"):
                job.wait(timeout=5.)
        finally:
            job.close()

    def test_wait_timeout_and_cleanup_stop_the_child(self):
        job = self.launch("import time; time.sleep(60)")
        try:
            with self.assertRaisesRegex(RuntimeError, "timeout"):
                job.wait(timeout=.05)
        finally:
            job.close()
        self.assertIsNotNone(job.process.poll())
        self.assertTrue(job.log.closed)

    def test_place_ready_does_not_wait_for_return_and_return_error_stays_separate(self):
        job = self.launch("""
import sys
from pathlib import Path
from run_y2m_loading import save
folder = Path(sys.argv[1])
save(folder / "background_place.json", {"status": "complete"})
save(folder / "background_return.json", {"status": "failed", "error": "unreachable return"})
raise SystemExit(1)
""")
        try:
            job.process.wait(timeout=5.)
            self.assertEqual(job.wait(timeout=1.)["status"], "complete")
            job.raise_if_failed()
            with self.assertRaisesRegex(RuntimeError, "unreachable return"):
                job.wait(timeout=1., stage="return")
        finally:
            job.close()

    def test_ready_place_can_be_consumed_while_worker_is_still_running(self):
        job = self.launch("""
import sys
import time
from pathlib import Path
from run_y2m_loading import save
save(Path(sys.argv[1]) / "background_place.json", {"status": "complete"})
time.sleep(60)
""")
        try:
            self.assertEqual(job.wait(timeout=5.)["status"], "complete")
            self.assertIsNone(job.process.poll())
        finally:
            job.close()

    def test_worker_return_failure_preserves_its_completed_place_report(self):
        job = self.launch("""
import sys
import run_y2m_loading as loading
loading.LoadingRun.prepare_place = lambda self: None
def fail(self):
    raise RuntimeError("Return not reachable")
loading.LoadingRun.prepare_return = fail
from y2m_background_plan import main
sys.argv = ["worker", "--run", sys.argv[1]]
main()
""")
        try:
            job.process.wait(timeout=5.)
            self.assertEqual(job.process.returncode, 1)
            self.assertEqual(job.wait()["status"], "complete")
            with self.assertRaisesRegex(RuntimeError, "Return not reachable"):
                job.wait(stage="return")
        finally:
            job.close()


if __name__ == "__main__":
    unittest.main()
