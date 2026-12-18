"""Batched validity checks preserve every state and reject missing/invalid replies."""

from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ros2_ws/tools"))
from y2m_path_validation import validate_path_states


class PathValidationTests(unittest.TestCase):
    def setUp(self):
        self.node = Mock()
        self.client = self.node.create_client.return_value
        self.client.wait_for_service.return_value = True
        self.service = SimpleNamespace(Request=lambda **kwargs: SimpleNamespace(**kwargs))
        self.state = SimpleNamespace(joint_state=SimpleNamespace(
            name=["left", "right"], position=[9., 0.]))
        self.requests = []
        self.futures = []
        def submit(request):
            self.requests.append(request)
            future = Mock()
            future.done.return_value = False
            future.result.return_value = SimpleNamespace(valid=True)
            self.futures.append(future)
            return future
        self.client.call_async.side_effect = submit

    def spin(self, node, future, **kwargs):
        self.assertEqual(len(self.requests), 3)
        future.done.return_value = True

    def run_check(self, spin=None):
        return validate_path_states(self.node, self.service, self.state, ["right"],
                                    [[.1], [.2], [.3]], spin or self.spin)

    def test_all_queries_submitted_before_wait_and_state_is_not_mutated(self):
        self.run_check()
        self.assertEqual([r.robot_state.joint_state.position for r in self.requests],
                         [[9., .1], [9., .2], [9., .3]])
        self.assertEqual(self.state.joint_state.position, [9., 0.])
        self.assertEqual({r.group_name for r in self.requests}, {"armright_group"})
        self.node.destroy_client.assert_called_once_with(self.client)

    def test_invalid_state_cancels_remaining_requests(self):
        def spin(node, future, **kwargs):
            future.done.return_value = True
            future.result.return_value = SimpleNamespace(valid=False)
        with self.assertRaisesRegex(RuntimeError, "no longer state-valid"):
            self.run_check(spin)
        for future in self.futures[1:]:
            future.cancel.assert_called_once()
        self.node.destroy_client.assert_called_once()

    def test_unanswered_batch_is_rejected_and_cancelled(self):
        with self.assertRaisesRegex(RuntimeError, "timed out"):
            self.run_check(lambda *args, **kwargs: None)
        for future in self.futures:
            future.cancel.assert_called_once()
        self.node.destroy_client.assert_called_once()

    def test_empty_reply_is_not_treated_as_valid(self):
        def spin(node, future, **kwargs):
            future.done.return_value = True
            future.result.return_value = None
        with self.assertRaisesRegex(RuntimeError, "no longer state-valid"):
            self.run_check(spin)

    def test_submission_error_cancels_already_sent_requests(self):
        submit = self.client.call_async.side_effect
        def fail_second(request):
            if self.futures:
                raise RuntimeError("transport failed")
            return submit(request)
        self.client.call_async.side_effect = fail_second
        with self.assertRaisesRegex(RuntimeError, "transport failed"):
            self.run_check()
        self.futures[0].cancel.assert_called_once()
        self.node.destroy_client.assert_called_once()

    def test_server_failure_does_not_leave_requests_or_client(self):
        self.client.wait_for_service.return_value = False
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            self.run_check()
        self.client.call_async.assert_not_called()
        self.node.destroy_client.assert_called_once()

    def test_large_path_uses_bounded_batches_without_dropping_points(self):
        def spin(node, future, **kwargs):
            self.assertLessEqual(sum(not f.done() for f in self.futures), 8)
            future.done.return_value = True
        path = [[float(i)] for i in range(25)]
        events = []
        validate_path_states(self.node, self.service, self.state, ["right"],
                             path, spin, record=events.append)
        self.assertEqual(len(self.requests), 25)
        self.assertEqual([r.robot_state.joint_state.position[1] for r in self.requests],
                         list(range(25)))
        self.assertEqual(events[0]["max_inflight"], 8)


if __name__ == "__main__":
    unittest.main()
