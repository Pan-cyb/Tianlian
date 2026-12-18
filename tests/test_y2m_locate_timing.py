"""Startup overlap and worker ownership without camera, CUDA, ROS, or motion."""

from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ros2_ws/tools"))
from locate_y2m_loading_target import capture_and_detect
from run_y2m_loading import DEFAULT_CONFIG, read


class LocateStartupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name)
        self.config = read(DEFAULT_CONFIG)

    def test_model_load_overlaps_capture_and_predict_uses_that_frame(self):
        loading, capturing = threading.Event(), threading.Event()
        worker = Mock()
        worker.predict.return_value = ["detection"]
        image, snapshot = object(), {"stamp_ns": 123}
        def load(cfg):
            loading.set()
            if not capturing.wait(2.):
                raise RuntimeError("Capture did not overlap model startup")
            return worker
        def capture(output, config):
            capturing.set()
            if not loading.wait(2.):
                raise RuntimeError("Model startup did not overlap capture")
            return image, snapshot
        with patch("locate_y2m_loading_target.PoseWorker", side_effect=load), \
                patch("locate_y2m_loading_target.capture", side_effect=capture):
            result = capture_and_detect(self.output, self.config)
        self.assertEqual(result, (["detection"], snapshot))
        worker.predict.assert_called_once_with(image, .5)
        worker.close.assert_called_once()
        report = read(self.output / "timing.json")
        self.assertEqual(report["status"], "complete")
        self.assertGreater(report["load_capture_overlap_s"], 0.)

    def test_capture_failure_closes_model_without_inference(self):
        worker = Mock()
        with patch("locate_y2m_loading_target.PoseWorker", return_value=worker), \
                patch("locate_y2m_loading_target.capture", side_effect=RuntimeError("no frame")):
            with self.assertRaisesRegex(RuntimeError, "no frame"):
                capture_and_detect(self.output, self.config)
        worker.close.assert_called_once()
        worker.predict.assert_not_called()
        self.assertEqual(read(self.output / "timing.json")["status"], "failed")

    def test_worker_failure_does_not_predict_or_mask_capture_failure(self):
        for capture_error in (False, True):
            capture = (Mock(side_effect=RuntimeError("capture failed")) if capture_error else
                       Mock(return_value=(object(), {})))
            with patch("locate_y2m_loading_target.PoseWorker",
                       side_effect=RuntimeError("model failed")), \
                    patch("locate_y2m_loading_target.capture", capture):
                with self.assertRaisesRegex(
                        RuntimeError, "capture failed" if capture_error else "model failed"):
                    capture_and_detect(self.output, self.config)


if __name__ == "__main__":
    unittest.main()
