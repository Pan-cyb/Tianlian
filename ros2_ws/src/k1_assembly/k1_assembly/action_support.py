"""Common action admission, errors, cancellation and structured reports."""

import json
import threading
import time

from rclpy.action import ActionServer, GoalResponse, CancelResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from k1_assembly_interfaces.action import Execute


def wait_result(future, timeout, cancelled=lambda: False):
    deadline = time.monotonic() + timeout
    while not future.done():
        if cancelled():
            raise InterruptedError("action canceled")
        if time.monotonic() > deadline:
            raise TimeoutError("ROS response timeout")
        time.sleep(0.02)
    return future.result()


class SerialActionServer:
    def install_action(self, name):
        self.guard = threading.Lock()
        self.busy = False
        self.callback_group = ReentrantCallbackGroup()
        self.action_server = ActionServer(
            self,
            Execute,
            name,
            self.execute_goal,
            goal_callback=self.accept_goal,
            cancel_callback=lambda goal: CancelResponse.ACCEPT,
            callback_group=self.callback_group,
        )

    def accept_goal(self, request):
        with self.guard:
            if self.busy:
                return GoalResponse.REJECT
            self.busy = True
            return GoalResponse.ACCEPT

    def publish_stage(self, goal, stage, detail=""):
        goal.publish_feedback(Execute.Feedback(stage=stage, detail=detail))

    def execute_goal(self, goal):
        result = Execute.Result()
        report = None
        try:
            report = self.perform(goal)
            if goal.is_cancel_requested:
                raise InterruptedError("action canceled")
            result.success = True
            result.message = "verified"
            result.report_json = json.dumps(report, ensure_ascii=False)
            goal.succeed()
        except BaseException as error:
            if isinstance(error, (SystemExit, KeyboardInterrupt)):
                error = InterruptedError(str(error))
            report = getattr(error, "report", None) or report or {}
            report.setdefault("stage", getattr(error, "stage", "preflight"))
            report.setdefault("reason", str(error) or type(error).__name__)
            result.success = False
            result.error_code = getattr(
                error, "code", "CANCELED" if isinstance(error, InterruptedError) else "TASK_FAILED"
            )
            result.message = report["reason"]
            result.report_json = json.dumps(report, ensure_ascii=False)
            self.get_logger().error(result.error_code + ": " + result.message)
            if goal.is_cancel_requested:
                goal.canceled()
            else:
                goal.abort()
        finally:
            with self.guard:
                self.busy = False
        return result
