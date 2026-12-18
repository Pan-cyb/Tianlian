"""Missing plan replies may be recomputed; returned failures are never hidden."""

from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ros2_ws/tools"))
from y2m_cartesian_request import request_cartesian_path


class CartesianRequestTests(unittest.TestCase):
    def make_node(self, done):
        node = Mock()
        clients = []
        for complete in done:
            client = Mock()
            client.wait_for_service.return_value = True
            client.call_async.return_value.done.return_value = complete
            clients.append(client)
        node.create_client.side_effect = clients
        return node, clients

    def test_reply_returns_without_retry_even_if_plan_code_is_failure(self):
        node, clients = self.make_node([True])
        response = clients[0].call_async.return_value.result.return_value
        response.error_code.val = -1
        self.assertIs(request_cartesian_path(node, object, "request", Mock()), response)
        self.assertEqual(node.create_client.call_count, 1)
        node.destroy_client.assert_called_once_with(clients[0])

    def test_missing_reply_is_cancelled_and_new_client_used_once(self):
        node, clients = self.make_node([False, True])
        spin, events = Mock(), []
        result = request_cartesian_path(node, object, "request", spin, record=events.append)
        self.assertIs(result, clients[1].call_async.return_value.result.return_value)
        clients[0].call_async.return_value.cancel.assert_called_once()
        self.assertEqual(node.destroy_client.call_count, 2)
        self.assertEqual([call.kwargs["timeout_sec"] for call in spin.call_args_list], [3., 30.])
        self.assertEqual(events[0]["event"], "reply_timeout")
        self.assertEqual(events[1]["attempt"], 2)
        for client in clients:
            client.call_async.assert_called_once_with("request")

    def test_two_timeouts_stop_without_a_third_request(self):
        node, clients = self.make_node([False, False])
        with self.assertRaisesRegex(RuntimeError, "two planning-only attempts"):
            request_cartesian_path(node, object, "request", Mock())
        self.assertEqual(node.create_client.call_count, 2)
        for client in clients:
            client.call_async.return_value.cancel.assert_called_once()
        self.assertEqual(node.destroy_client.call_count, 2)

    def test_unavailable_or_empty_or_failed_future_is_not_retried(self):
        for case in ("unavailable", "empty", "exception"):
            node, clients = self.make_node([True])
            client = clients[0]
            if case == "unavailable":
                client.wait_for_service.return_value = False
            elif case == "empty":
                client.call_async.return_value.result.return_value = None
            else:
                client.call_async.return_value.result.side_effect = RuntimeError("failed future")
            with self.assertRaises(RuntimeError):
                request_cartesian_path(node, object, "request", Mock())
            self.assertEqual(node.create_client.call_count, 1)
            node.destroy_client.assert_called_once_with(client)


if __name__ == "__main__":
    unittest.main()
