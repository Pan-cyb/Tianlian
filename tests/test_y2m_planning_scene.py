"""Read retries never send motion or reuse late planning-scene responses."""

from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ros2_ws/tools"))
from y2m_planning_scene import read_planning_scene


class PlanningSceneTests(unittest.TestCase):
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

    def test_normal_reply_is_not_retried(self):
        node, clients = self.make_node([True])
        result = read_planning_scene(node, object, "payload", Mock())
        self.assertIs(result, clients[0].call_async.return_value.result.return_value)
        self.assertEqual(node.create_client.call_count, 1)
        node.destroy_client.assert_called_once_with(clients[0])

    def test_timeout_recreates_reader_once(self):
        node, clients = self.make_node([False, True])
        events = []
        spin = Mock()
        result = read_planning_scene(node, object, "payload", spin, record=events.append)
        self.assertIs(result, clients[1].call_async.return_value.result.return_value)
        clients[0].call_async.return_value.cancel.assert_called_once()
        self.assertEqual(node.destroy_client.call_count, 2)
        self.assertEqual(events[0]["attempt"], 1)
        self.assertEqual(events[0]["timeout_s"], 1.)
        self.assertEqual(events[1]["event"], "read_complete")
        self.assertEqual([call.kwargs["timeout_sec"] for call in spin.call_args_list],
                         [1., 10.])
        for call in node.create_client.call_args_list:
            self.assertEqual(call.args[1], "/get_planning_scene")

    def test_two_timeouts_stop_without_more_attempts(self):
        node, clients = self.make_node([False, False])
        with self.assertRaisesRegex(RuntimeError, "two read-only attempts"):
            read_planning_scene(node, object, "payload", Mock())
        self.assertEqual(node.create_client.call_count, 2)
        self.assertEqual(node.destroy_client.call_count, 2)
        for client in clients:
            client.call_async.return_value.cancel.assert_called_once()

    def test_unavailable_service_or_exception_is_not_masked(self):
        node, clients = self.make_node([True])
        clients[0].wait_for_service.return_value = False
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            read_planning_scene(node, object, "payload", Mock())
        clients[0].call_async.assert_not_called()
        node.destroy_client.assert_called_once()

    def test_short_caller_budget_is_not_extended_by_fast_first_read(self):
        node, _ = self.make_node([False, True])
        spin = Mock()
        read_planning_scene(node, object, "payload", spin, timeout=.2)
        self.assertEqual([call.kwargs["timeout_sec"] for call in spin.call_args_list],
                         [.2, .2])


if __name__ == "__main__":
    unittest.main()
