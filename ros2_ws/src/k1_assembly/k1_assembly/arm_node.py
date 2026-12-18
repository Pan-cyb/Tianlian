"""Left and right action nodes share admission and motion, not process state."""

import json

import numpy as np
import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_srvs.srv import Trigger
from k1_assembly_interfaces.srv import ValidateLease
from k1_motion.cancellation import bind_cancel

from .action_support import SerialActionServer, wait_result
from .checkpoint_runner import CheckpointRunner, atomic_json
from .configuration import ConfigurationError
from .node_configuration import load_node_configuration
from .report_directory import ReportDirectory
from .ros_runtime import RosRuntime
from .workflows import describe, pick_place, fasten_cycle, unload


class ArmNode(Node, SerialActionServer):
    def __init__(self, side):
        super().__init__("assembly_" + side)
        self.side = side
        self.configuration = load_node_configuration(self)
        self.install_action("/assembly/" + side + "/run")
        self.lease = self.create_client(
            ValidateLease, "/assembly/validate_lease", callback_group=self.callback_group
        )
        self.runtime = RosRuntime(self, self.configuration, side)
        self.create_service(
            Trigger,
            "/assembly/" + side + "/status",
            self.status,
            callback_group=self.callback_group,
        )

    def status(self, request, response):
        response.success = not self.busy
        response.message = json.dumps(
            dict(side=self.side, busy=self.busy, fingerprint=self.configuration.fingerprint)
        )
        return response

    def perform(self, goal):
        supplied = json.loads(goal.request.arguments_json or "{}")
        command = goal.request.command
        allowed = (
            ["pick_place", "regrasp", "prepare_scene", "unload"]
            if self.side == "left"
            else ["fasten_cycle", "move_pose"]
        )
        if command not in allowed:
            raise ConfigurationError("UNSUPPORTED", command + " does not belong to " + self.side)
        if not self.lease.wait_for_service(timeout_sec=3):
            raise ConfigurationError("COORDINATOR_OFFLINE", "send commands through /assembly/run")
        response = wait_result(
            self.lease.call_async(
                ValidateLease.Request(
                    token=supplied.get("_lease", ""), side=self.side, command=command
                )
            ),
            5,
        )
        if not response.valid:
            raise ConfigurationError("INVALID_LEASE", response.message)
        if supplied.get("_fingerprint") != self.configuration.fingerprint:
            raise ConfigurationError(
                "CONFIG_MISMATCH",
                "planner/arm configuration differs; restart with one config directory",
            )
        part = supplied["workpiece"]
        profile = self.configuration.preflight(part, [command], goal.request.execute, supplied)
        if command == "prepare_scene" and goal.request.execute:
            raise ConfigurationError("prepare_scene never accepts execute=true")
        storage = ReportDirectory(self.configuration.data_path("reports"), command, part, self.side)
        folder = storage.path
        resume = supplied.get("resume_report")
        runner = None
        try:
            if resume:
                resume = self.configuration.data_path(resume)
            # 阶段间隔来自 station.json，缺省不等待；非法值退回 0，
            # 免得一个写错的配置变成每一段都多停几秒的莫名节拍。
            try:
                stage_interval = float(
                    self.configuration.station["execution"].get("stage_interval_s", 0.0)
                )
            except (KeyError, TypeError, ValueError):
                stage_interval = 0.0
            if not 0.0 <= stage_interval <= 10.0:
                stage_interval = 0.0
            if self.side == "left":
                stage_interval = 0.0  # Feedback/process waits remain inside their operations.
            runner = CheckpointRunner(
                folder,
                part,
                command,
                goal.request.execute,
                self.configuration.fingerprint,
                lambda stage, detail: self.publish_stage(goal, command + "/" + stage, detail),
                lambda: goal.is_cancel_requested,
                resume,
                report_directory=storage,
                stage_interval_s=stage_interval,
            )
            atomic_json(
                folder / "configuration.json",
                dict(station=self.configuration.station, workpiece=profile),
            )
            runner.report["staging_clear_confirmed"] = supplied.get("staging_clear_confirmed") is True
            automatic = command == "pick_place" and profile.get("regrasp", {}).get("configured")
            if not goal.request.execute and command not in ["prepare_scene", "regrasp"] and not automatic:
                runner.report["preview"] = describe(profile, command)
                return runner.complete("dry_run_no_motion")
            with bind_cancel(lambda: goal.is_cancel_requested):
                self.runtime.bind(runner, profile)
                if command == "regrasp":
                    from .regrasp import regrasp
                    return regrasp(self.runtime, runner, profile, not goal.request.execute)
                if command in ["pick_place", "prepare_scene"]:
                    return pick_place(self.runtime, runner, profile, command == "prepare_scene")
                if command == "fasten_cycle":
                    return fasten_cycle(self.runtime, runner, profile)
                if command == "unload":
                    return unload(
                        self.runtime, runner, profile,
                        fixture_loaded_confirmed=supplied.get("fixture_loaded_confirmed") is True,
                    )
                target = np.array(supplied["pose_mm"], dtype=float)
                runner.step("move_pose", lambda: self.runtime.move(target, "move_pose"))
                return runner.complete("executed_and_verified")
        except BaseException as error:
            if runner is not None:
                runner.fail(error)
                error.report = dict(
                    stage=runner.report["active_stage"] or "preflight",
                    reason=str(error), report_path=str(runner.path), workpiece=part,
                )
            else:
                failed = dict(
                    storage.metadata(), workpiece=part, command=command,
                    execute=goal.request.execute, fingerprint=self.configuration.fingerprint,
                    status="failed", stage="preflight", reason=str(error),
                    error_code=getattr(error, "code", "CONFIGURATION"),
                )
                storage.finish(failed, atomic_json)
                error.report = failed
            raise
        finally:
            if self.side == "left":
                self.runtime.left_plans.reset()
            self.runtime.runner = None


def run(side):
    rclpy.init()
    node = ArmNode(side)
    executor = MultiThreadedExecutor(num_threads=6)
    executor.add_node(node)
    try:
        executor.spin()
    finally:
        executor.shutdown()
        node.runtime.scene.close(node)
        node.runtime.motion.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def left_main():
    run("left")


def right_main():
    run("right")
