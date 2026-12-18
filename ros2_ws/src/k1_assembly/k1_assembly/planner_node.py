"""Only public task entry: one cycle lease, serial arm actions, bounded cancellation."""

import json
import time
import uuid

import rclpy
from rclpy.action import ActionClient, GoalResponse
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import Bool
from std_srvs.srv import Trigger
from k1_assembly_interfaces.action import Execute
from k1_assembly_interfaces.srv import ValidateLease

from .action_support import SerialActionServer, wait_result
from .checkpoint_runner import atomic_json
from .configuration import ConfigurationError
from .node_configuration import load_node_configuration
from .report_directory import ReportDirectory
from .workflows import expected_phase_status


class PlannerNode(Node, SerialActionServer):
    def __init__(self):
        super().__init__("assembly_planner")
        self.configuration = load_node_configuration(self)
        self.install_action("/assembly/run")
        self.arms = {
            side: ActionClient(
                self, Execute, "/assembly/" + side + "/run", callback_group=self.callback_group
            )
            for side in ["left", "right"]
        }
        self.active_token = None
        self.active_phase = None
        self.faulted = False
        self.create_service(
            ValidateLease,
            "/assembly/validate_lease",
            self.validate_lease,
            callback_group=self.callback_group,
        )
        self.create_service(
            Trigger, "/assembly/status", self.status, callback_group=self.callback_group
        )

    def status(self, request, response):
        response.success = not self.busy and not self.faulted
        response.message = json.dumps(
            dict(
                busy=self.busy,
                phase=self.active_phase,
                faulted=self.faulted,
                workpieces=list(self.configuration.registry),
            )
        )
        return response

    def accept_goal(self, request):
        if self.faulted:
            return GoalResponse.REJECT
        return super().accept_goal(request)

    def validate_lease(self, request, response):
        response.valid = (
            bool(self.active_token)
            and request.token == self.active_token
            and self.active_phase == (request.side, request.command)
        )
        response.message = (
            "valid" if response.valid else "no matching coordinator phase; use /assembly/run"
        )
        return response

    def require_relay_off(self):
        """打螺丝前确认所有继电器通道都处于断开状态。

        继电器节点是 topic 单向控制 + 状态反馈，没有应答码；进动作之前先用一次
        现地反馈确认全部通道为 OFF，避免上一次残留的吸合状态带病进入流程。
        """
        relay = self.configuration.station["relay"]
        channels = sorted(set(relay["channels"].values()))
        states = {channel: None for channel in channels}
        subscriptions = []
        for channel in channels:
            def callback(message, channel=channel):
                states[channel] = bool(message.data)

            subscriptions.append(
                self.create_subscription(
                    Bool,
                    f"/relay/ch{channel}/state",
                    callback,
                    10,
                    callback_group=self.callback_group,
                )
            )
        try:
            deadline = time.monotonic() + max(2.0, 10.0 / float(relay["state_rate_hz"]))
            while time.monotonic() < deadline and any(v is None for v in states.values()):
                time.sleep(0.02)
            missing = [c for c, v in states.items() if v is None]
            if missing:
                raise ConfigurationError(
                    "DEPENDENCY_NOT_READY",
                    "relay state feedback missing for channel(s) " + str(missing),
                )
            closed = sorted(c for c, v in states.items() if v)
            if closed:
                raise ConfigurationError("RELAY_NOT_OFF", "channels still on: " + str(closed))
            return states
        finally:
            for subscription in subscriptions:
                self.destroy_subscription(subscription)

    def perform(self, goal):
        arguments = json.loads(goal.request.arguments_json or "{}")
        if not isinstance(arguments, dict):
            raise ConfigurationError("arguments_json must be an object")
        supported = {
            "workpiece",
            "fixture_empty_confirmed",
            "fixture_loaded_confirmed",
            "output_clear_confirmed",
            "staging_clear_confirmed",
            "resume_report",
            "pose_mm",
        }
        if set(arguments) - supported:
            raise ConfigurationError(
                "unknown task arguments: " + ", ".join(sorted(set(arguments) - supported))
            )
        part = str(arguments.get("workpiece", "A")).upper()
        storage = ReportDirectory(
            self.configuration.data_path("reports"), goal.request.command, part, "planner",
        )
        folder = storage.path
        report = dict(
            storage.metadata(),
            workpiece=part,
            command=goal.request.command,
            execute=goal.request.execute,
            phases=[],
            fingerprint=self.configuration.fingerprint,
            status="running",
        )
        atomic_json(folder / "result.json", report)
        atomic_json(
            folder / "request.json",
            dict(command=goal.request.command, execute=goal.request.execute, arguments=arguments),
        )
        self.active_token = uuid.uuid4().hex
        try:
            phases = self.configuration.phases(part, goal.request.command)
            if arguments.get("resume_report") and goal.request.command == "full_cycle":
                raise ConfigurationError(
                    "resume a single stopped phase, not full_cycle; no automatic re-grasp or re-fastening"
                )
            self.configuration.preflight(part, phases, goal.request.execute, arguments)
            automatic = self.configuration.workpiece(part).get("regrasp", {}).get("configured", False)
            if goal.request.execute or goal.request.command in ["prepare_scene", "regrasp"] or (
                goal.request.command == "pick_place" and automatic
            ):
                names = self.get_node_names()
                needed = {"assembly_planner", "assembly_left", "assembly_right"}
                if any(p in phases for p in ["pick_place", "regrasp", "prepare_scene", "unload"]):
                    needed.add("assembly_main_camera")
                if "fasten_cycle" in phases:
                    needed.add(self.configuration.station["relay"]["node_name"])
                for name in needed:
                    if names.count(name) != 1:
                        raise ConfigurationError(
                            "DUPLICATE_OR_MISSING_NODE",
                            f"{name}: expected exactly one node, found {names.count(name)}",
                        )
                services = []
                if any(p in phases for p in ["pick_place", "regrasp", "prepare_scene", "unload"]):
                    services.append("/assembly/main_camera/status")
                for service in services:
                    client = self.create_client(Trigger, service, callback_group=self.callback_group)
                    try:
                        if not client.wait_for_service(timeout_sec=3):
                            raise ConfigurationError("DEPENDENCY_OFFLINE", service)
                        value = wait_result(client.call_async(Trigger.Request()), 5)
                        if not value.success:
                            raise ConfigurationError(
                                "DEPENDENCY_NOT_READY", service + ": " + value.message
                            )
                        if service.startswith("/assembly/main_camera/"):
                            if (
                                json.loads(value.message).get("fingerprint")
                                != self.configuration.fingerprint
                            ):
                                raise ConfigurationError(
                                    "CONFIG_MISMATCH", "camera and planner configuration differ"
                                )
                    finally:
                        self.destroy_client(client)
                if "fasten_cycle" in phases:
                    self.require_relay_off()
            if goal.request.command == "prepare_scene" and goal.request.execute:
                raise ConfigurationError("prepare_scene never accepts execute=true")
            # Check every arm endpoint needed by the cycle before the first movement.
            for phase in phases:
                side = "right" if phase in ["fasten_cycle", "move_pose"] else "left"
                if not self.arms[side].wait_for_server(timeout_sec=5):
                    raise ConfigurationError("ARM_OFFLINE", side + " action server unavailable")
            for phase in phases:
                if goal.is_cancel_requested:
                    raise InterruptedError("canceled before phase " + phase)
                side = "right" if phase in ["fasten_cycle", "move_pose"] else "left"
                self.active_phase = (side, phase)
                payload = dict(
                    arguments,
                    workpiece=part,
                    _lease=self.active_token,
                    _fingerprint=self.configuration.fingerprint,
                )
                request = Execute.Goal(
                    command=phase, execute=goal.request.execute, arguments_json=json.dumps(payload)
                )
                self.publish_stage(goal, phase, side)
                pending = self.arms[side].send_goal_async(
                    request,
                    feedback_callback=lambda f: self.publish_stage(
                        goal, f.feedback.stage, f.feedback.detail
                    ),
                )
                try:
                    handle = wait_result(pending, 8)
                except TimeoutError:
                    # A late accepted goal must be canceled, never abandoned.
                    pending.add_done_callback(
                        lambda f: (
                            f.result().cancel_goal_async()
                            if f.result() and f.result().accepted
                            else None
                        )
                    )
                    self.faulted = True
                    raise
                if not handle or not handle.accepted:
                    raise ConfigurationError("ARM_BUSY", phase + " rejected by " + side)
                future = handle.get_result_async()
                cancel_sent = False
                deadline = time.monotonic() + self.configuration.station["cycle_timeout_s"]
                while not future.done():
                    if (
                        goal.is_cancel_requested or time.monotonic() > deadline
                    ) and not cancel_sent:
                        handle.cancel_goal_async()
                        cancel_sent = True
                    if time.monotonic() > deadline + 30:
                        self.faulted = True
                        raise TimeoutError("arm did not acknowledge trajectory cancellation")
                    time.sleep(0.02)
                wrapped = future.result()
                data = json.loads(wrapped.result.report_json or "{}")
                report["phases"].append(
                    dict(command=phase, action_status=wrapped.status, result=data)
                )
                atomic_json(folder / "result.json", report)
                if not wrapped.result.success or wrapped.status != 4:
                    if wrapped.result.error_code == "CONTROL_STATE_UNKNOWN":
                        self.faulted = True
                    error = ConfigurationError(
                        wrapped.result.error_code or "ARM_FAILED",
                        data.get("reason") or wrapped.result.message,
                    )
                    error.report = dict(data, stage=data.get("stage", phase))
                    raise error
                expected = expected_phase_status(phase, goal.request.execute, automatic=automatic)
                if data.get("state", {}).get("picking_strategy"):
                    report["picking_strategy"] = data["state"]["picking_strategy"]
                if data.get("status") != expected or data.get("workpiece") != part:
                    raise ConfigurationError(
                        "CHECKPOINT_MISMATCH", phase + " returned an unexpected checkpoint"
                    )
                if cancel_sent:
                    raise InterruptedError("phase canceled or exceeded task deadline")
            report["status"] = (
                "completed_and_returned" if goal.request.execute else "dry_run_no_motion"
            )
            if goal.request.command == "prepare_scene":
                report["status"] = "scene_prepared_no_motion"
            if goal.request.command == "regrasp" and not goal.request.execute:
                report["status"] = "regrasp_planned_no_motion"
            if goal.request.command == "pick_place" and not goal.request.execute and automatic:
                report["status"] = "pick_place_planned_no_motion"
            storage.finish(report, atomic_json)
            return report
        except BaseException as error:
            report.update(
                status="canceled" if isinstance(error, InterruptedError) else "failed",
                reason=str(error),
                error_code=getattr(error, "code", "TASK_FAILED"),
                stage=self.active_phase[1] if self.active_phase else "preflight",
            )
            storage.finish(report, atomic_json)
            if not getattr(error, "report", None):
                error.report = report
            raise
        finally:
            self.active_token = None
            self.active_phase = None


def main():
    rclpy.init()
    node = PlannerNode()
    executor = MultiThreadedExecutor(num_threads=6)
    executor.add_node(node)
    try:
        executor.spin()
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
