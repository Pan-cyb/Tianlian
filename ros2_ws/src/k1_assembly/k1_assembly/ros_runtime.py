"""ROS effects used by workflows; one persistent motion client per arm node."""

from contextlib import contextmanager
import copy
import json
import time
from pathlib import Path

import numpy as np
import rclpy.time
from scipy.spatial.transform import Rotation
from tf2_ros import TransformException
from moveit_msgs.srv import GetPositionFK
from std_msgs.msg import Bool, Float32, Empty, Float64MultiArray
from k1_assembly_interfaces.srv import Observe
from k1_motion.arm_motion import ArmMotion, IKUnavailable
from k1_motion.cancellation import uncancelled
from k1_motion.contact_scope import allowed_pairs
from k1_motion.planning_scene import SceneClient, box, remove
from k1_motion.trajectory_policy import payload_guard

from .configuration import ConfigurationError, digest, read_json
from .finish_cache import same_pose
from .regrasp_speed import pick_speed_parameters
from .task_geometry import nominal_placed_body, part_body, return_waypoints, tip_pose, unload_poses


class RosRuntime:
    def __init__(self, node, configuration, side):
        self.node = node
        self.configuration = configuration
        self.side = side
        self.spec = configuration.station["arms"][side]
        self.table_z = configuration.station["table_z_mm"]
        self.base_frame = configuration.station["base_frame"]
        self.cfg = dict(
            base_frame=self.base_frame,
            tip_frame=self.spec["tool_link"],
            execution=copy.deepcopy(configuration.station["execution"]),
        )
        self.motion = ArmMotion(node, self.cfg, self.spec)
        self.scene = SceneClient(node, self.motion, self.base_frame)
        self.observe_client = node.create_client(
            Observe, "/assembly/main_camera/observe", callback_group=self.motion.cb
        )
        # 电批/气缸都走 USR-IO808 继电器模块：每路一个 Float32 控制话题（值 = 吸合秒数，
        # <=0 立即断开）+ 一个 Bool 状态反馈话题。脉冲时长由继电器节点自己计时。
        self.relay = configuration.station["relay"]
        self.relay_channels = dict(self.relay["channels"])
        self.relay_publishers = {}
        self.relay_states = {}
        self.relay_stamps = {}
        self.tool_on_since = None
        for role, channel in self.relay_channels.items():
            self.relay_states[channel] = None
            self.relay_stamps[channel] = 0.0
            self.relay_publishers[role] = node.create_publisher(
                Float32, f"/relay/ch{channel}", 10
            )
            node.create_subscription(
                Bool,
                f"/relay/ch{channel}/state",
                self._relay_state_cb(channel),
                10,
                callback_group=self.motion.cb,
            )
        # 视觉检测桥（k1_vision）：/vision_1 触发一次，/vision_detection 回结果。
        self.vision_pub = node.create_publisher(Empty, "/vision_1", 10)
        self.vision_detection = None
        self.vision_stamp = 0.0
        node.create_subscription(
            Float64MultiArray,
            "/vision_detection",
            self._vision_detection_cb,
            10,
            callback_group=self.motion.cb,
        )
        self.runner = None
        self.profile = None
        from .finish_cache import FinishTrajectoryCache
        self.finish_cache = FinishTrajectoryCache(self)
        from .pick_return_cache import PickReturnCache
        self.pick_return_cache = PickReturnCache(self)
        from .unload_cache import UnloadTrajectoryCache
        self.unload_cache = UnloadTrajectoryCache(self)
        self.left_plans = None
        if side == "left":
            from .left_plans import LeftPlans
            self.left_plans = LeftPlans(self)
        self.supports_b_placement_tilt = side == "left"
        self.supports_pick_shortcuts = True
        self.pick_return_preflight = None
        self.pick_return_pending = None

    def bind(self, runner, profile):
        self.runner = runner
        self.profile = profile
        if getattr(self, "left_plans", None) is not None:
            self.left_plans.reset()
        self.pick_return_preflight = None
        self.pick_return_pending = None
        self.pick_return_cache.reset()
        self.unload_cache.active = None
        self.finish_cache.pending = None
        self.finish_cache.active = None
        self.finish_cache.preflight = None
        self.motion.optimization_records = {}
        self.final_trajectories = {}
        self.motion.trajectory_scales.clear()
        self.motion.cartesian_plan_geometry.clear()
        self.set_speed("approach", profile)
        self.wait_ready()
        if runner.report.get("resumed_from"):
            expected = runner.state.get("verified_joints")
            actual = self.joints()
            if not expected or max(abs(actual[n] - value) for n, value in expected.items()) > 0.005:
                raise ConfigurationError(
                    "RECOVERY_REQUIRED", "robot no longer matches the last verified checkpoint"
                )

    def wait_ready(self):
        deadline = time.monotonic() + 8
        while True:
            try:
                self.motion.state()
                self.current()
                break
            except ValueError:
                self.runner.check_cancel()
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.05)
        world = self.scene.read()
        import rclpy.time

        transform = self.motion.tf.lookup_transform("world", self.base_frame, rclpy.time.Time())
        position = transform.transform.translation
        rotation = transform.transform.rotation
        if (
            np.linalg.norm([position.x, position.y, position.z]) > 1e-6
            or abs(abs(rotation.w) - 1) > 1e-6
        ):
            raise ValueError(
                "configured world coordinates require world and base_frame to coincide"
            )
        links = self.scene.link_names()
        if self.spec["tool_link"] not in links:
            raise ValueError("configured TCP link is absent from the active robot model")
        if (
            not any(
                obj.id == self.configuration.station["table_object_id"]
                for obj in world.world.collision_objects
            )
            and self.configuration.station["table_object_id"] not in links
        ):
            raise ValueError(
                "configured table collision object is absent; load the verified station scene"
            )

    def ids(self, profile=None):
        key = (profile or self.profile)["id"].lower()
        return {
            role: f"assembly_{key}_{role}"
            for role in ["source", "held", "placed", "fixture", "output"]
        }

    def current(self):
        return self.motion.current()

    def joints(self):
        state = self.motion.state().joint_state
        return dict(zip(state.name, map(float, state.position)))

    def record_state(self):
        self.runner.state["verified_joints"] = self.joints()

    def motion_stage_limits(self, profile, name):
        processing = getattr(self, "cfg", {}).get("execution", {}).get("trajectory_processing")
        if not processing:
            return None
        from k1_motion.processing_config import motion_stage_limits
        return motion_stage_limits(profile, name, self.runner.report.get("command"), self.side, processing["default_scales"])

    def set_motion_stage(self, profile, name):
        limits = self.motion_stage_limits(profile, name)
        if limits is not None:
            self.cfg["execution"]["motion_limits"] = limits

    def set_speed(self, stage, profile, descent=False):
        self.cfg["execution"].update(pick_speed_parameters(profile, stage, descent))
        processing = self.cfg["execution"].get("trajectory_processing")
        if processing:
            from k1_motion.processing_config import stage_limits
            section = profile.get("regrasp", {}) if stage.startswith(("relay_", "regrasp_")) else profile["pick_place"]
            self.cfg["execution"]["motion_limits"] = stage_limits(section, stage, processing["default_scales"])
        from k1_assembly.regrasp_speed import REGRASP_SPEED_STAGES
        key = "descent_velocity_scale" if descent else "velocity_scale"
        if stage in REGRASP_SPEED_STAGES and key in profile.get("regrasp", {}):
            self.cfg["execution"]["regrasp_velocity_scale"] = True
        else:
            self.cfg["execution"].pop("regrasp_velocity_scale", None)

    def set_fastening_speed(self, settings, name, descent=None):
        self.cfg["execution"].pop("regrasp_velocity_scale", None)
        if descent is None:
            descent = name.endswith("descend")
        # 缺省三个动作阶段共用工件级的速度缩放；单给某一阶段写 speed_scales 时
        # 优先用它，这样调快 8mm 拧紧下压不会连带把 57mm 对准下探也一起拉满。
        scales = settings.get("speed_scales") or {}
        self.cfg["execution"]["velocity_scale"] = scales.get(
            name, settings["descent_velocity_scale"] if descent else settings["velocity_scale"]
        )
        # 倍率只做阶段分配：3.0 是共享运动库的硬上限，不放宽，想更快就抬速度缩放。
        processing = self.cfg["execution"].get("trajectory_processing")
        if processing:
            from k1_motion.processing_config import stage_limits
            self.cfg["execution"]["motion_limits"] = stage_limits(settings, name, processing["default_scales"])
        overrides = settings.get("speed_multipliers") or {}
        self.cfg["execution"]["trajectory_speed_multiplier"] = overrides.get(
            name, settings["speed_multiplier"]
        )

    def set_unload_speed(self, settings, name):
        self.cfg["execution"].pop("regrasp_velocity_scale", None)
        self.cfg["execution"]["velocity_scale"] = (
            settings["descent_velocity_scale"]
            if name in ["unload_grasp", "unload_release"]
            else settings["velocity_scale"]
        )
        self.cfg["execution"]["trajectory_speed_multiplier"] = settings["speed_multipliers"][name]
        processing = self.cfg["execution"].get("trajectory_processing")
        if processing:
            from k1_motion.processing_config import stage_limits
            self.cfg["execution"]["motion_limits"] = stage_limits(settings, name, processing["default_scales"])

    def startup_open(self, profile):
        ids = self.ids(profile)
        existing = self.scene.read()
        attached = existing.robot_state.attached_collision_objects
        if attached:
            if len(attached) != 1 or attached[0].object.id != ids["held"]:
                raise ConfigurationError(
                    "RECOVERY_REQUIRED", "unexpected attached object; operator recovery required"
                )
            if self.runner.report["command"] not in ["pick_place", "regrasp"]:
                raise ConfigurationError(
                    "RECOVERY_REQUIRED", "attached payload requires a new pick_place recovery"
                )
        self.gripper(True)
        self.assert_open()
        details = dict(gripper="open_verified")
        if self.runner.report["command"] in ["pick_place", "regrasp"]:
            # A fresh pick/place explicitly starts over: release, discard this part's
            # dynamic history, return home, then observe again. Never invent a source
            # at the release pose (which overlaps the stationary tool).
            reset_ids = {ids[role] for role in ("source", "held", "placed", "output")}
            detached = []
            for item in attached:
                item = copy.deepcopy(item)
                item.object.operation = item.object.REMOVE
                detached.append(item)
            if detached:
                self.scene.update(attached=detached)
            present = {obj.id for obj in self.scene.read().world.collision_objects}
            world = [remove(name, self.base_frame) for name in sorted(reset_ids & present)]
            if world:
                self.scene.update(world)
            after = self.scene.read()
            remaining = reset_ids & {obj.id for obj in after.world.collision_objects}
            if remaining or after.robot_state.attached_collision_objects:
                raise ConfigurationError(
                    "SCENE_RESET_FAILED", "dynamic workpiece models remain after reset"
                )
            details["cleared_model_ids"] = sorted(reset_ids)
            self.runner.state["startup_scene_reset"] = details.copy()
            self.runner.flush()
        self.record_state()
        return details

    def gripper(self, opening):
        self.runner.motion_started()
        self.motion.last_gripper_command = None
        try:
            self.motion.gripper(opening)
        finally:
            if self.motion.last_gripper_command:
                self.runner.state.setdefault("gripper_commands", []).append(dict(
                    stage=self.runner.report["active_stage"],
                    **copy.deepcopy(self.motion.last_gripper_command),
                ))
                self.runner.flush()
        self.record_state()

    def assert_held(self):
        position, status = self.motion.grip_pos, self.motion.grip_status
        if (
            not position
            or not status
            or not 5 <= position[0] <= 995
            or status[0] != 2
            or time.monotonic() - min(position[1], status[1]) > 0.5
        ):
            raise ValueError("fresh held-contact gripper feedback missing")

    def assert_open(self):
        position, status = self.motion.grip_pos, self.motion.grip_status
        if (
            not position or not status
            or position[0] < self.cfg["execution"]["gripper_open_feedback_min"]
            or status[0] != 1
            or time.monotonic() - min(position[1], status[1]) > 0.5
        ):
            raise ConfigurationError(
                "GRIPPER_NOT_OPEN",
                f"home/task requires fresh OPEN feedback; position="
                f"{position[0] if position else None}, status={status[0] if status else None}",
            )

    def prepare_pick_return(self, profile, stage):
        from .pick_shortcuts import plan_return
        self.assert_open()
        self.pick_return_pending = None
        failures = []
        candidate = self.pick_return_preflight
        for use_candidate in ([candidate, None] if candidate else [None]):
            try:
                records = plan_return(self, profile, stage + "_", route=self.motion_route(),
                                      candidate=use_candidate)
            except ValueError as error:
                failures.append(str(error))
                continue
            self.pick_return_pending = records
            self.runner.state.setdefault("pick_shortcuts", {}).update(
                return_direct=True, return_fallbacks=failures)
            return True
        self.runner.state.setdefault("pick_shortcuts", {}).update(
            return_direct=False, return_fallbacks=failures)
        return False

    def unload_home(self, profile):
        """Open at the output, then joint-plan home with endpoint-only contact auditing."""
        from .pick_shortcuts import plan_output_return, restore
        self.assert_open()
        self.set_speed("return_home", profile)
        processing = getattr(self, "cfg", {}).get("execution", {}).get("trajectory_processing")
        if processing:
            from k1_motion.processing_config import stage_limits
            self.cfg["execution"]["motion_limits"] = stage_limits(profile["unload"], "return_home", processing["default_scales"])
        # Plan and audit all joint segments before the first physical command.
        records = plan_output_return(self, profile)
        with self.contacts("output_tool", profile):
            for index, record in enumerate(records):
                path = restore(self, record)
                self.motion.verify_general_path(path, record["target"])
                self.execute(path, record["target"], f"return_home_{index}")
        self.assert_open()
        data = read_json(self.configuration.data_path(self.spec["home_file"]))
        home = data.get("joints_rad") or dict(zip(data["joint_names"], data["points"][0]["positions"]))
        actual = self.joints()
        if any(not np.isfinite(actual[n]) or abs(actual[n] - v) > .005 for n, v in home.items()):
            raise ValueError("recorded initial joint pose not reached")
        self.record_state()
        return dict(direct_return=True, vertical_retreat=False, segments=len(records))

    def home(self, clearance_z, stage):
        if clearance_z is None and self.runner.report.get("command") == "unload":
            return self.unload_home(self.profile)
        # Only the post-placement return is persistent; startup home stays unchanged.
        cache = getattr(self, "pick_return_cache", None)
        if clearance_z is None and getattr(self, "pick_return_pending", None) is None and cache is not None:
            cached = cache.load()
            if cached is not None:
                self.pick_return_pending = cached
        if (clearance_z is None and getattr(self, "pick_return_pending", None) is None
                and self.runner.state.get("pick_shortcuts", {}).get("return_direct")
                and self.runner.report.get("resumed_from")):
            if not self.prepare_pick_return(self.profile, stage):
                raise ConfigurationError("RECOVERY_REQUIRED", "direct return must be replanned after resume")
        if clearance_z is None and getattr(self, "pick_return_pending", None) is not None:
            from .pick_shortcuts import plan_return, restore
            self.assert_open()
            self.set_speed(stage, self.profile)
            pending = self.pick_return_pending
            self.pick_return_pending = None
            # Verify the complete return before executing any of it. Motion failures
            # propagate; a partially executed shortcut is never retried as a fallback.
            records = plan_return(self, self.profile, stage + "_", candidate=pending)
            with self.contacts("placed_tool", self.profile):
                for index, record in enumerate(records):
                    path = restore(self, record)
                    self.motion.verify_general_path(path, record["target"])
                    self.execute(path, record["target"], f"{stage}_{index}")
            self.assert_open()
            self.record_state()
            if cache is not None:
                records = [getattr(self, "final_trajectories", {}).get(f"{stage}_{i}", record) for i, record in enumerate(records)]
                cache.store(records)
            return dict(direct_return=True, segments=len(records),
                        cache=self.runner.state.get("pick_return_cache"))
        if self.side == "left":
            self.assert_open()
        self.set_speed(stage, self.profile)
        data = read_json(self.configuration.data_path(self.spec["home_file"]))
        home = data.get("joints_rad")
        if home is None:
            home = dict(zip(data["joint_names"], data["points"][0]["positions"]))
        if set(home) != set(self.spec["joint_names"]):
            raise ValueError("home teaching has wrong arm joints")
        actual = self.joints()
        if max(abs(actual[n] - home[n]) for n in home) <= 0.005:
            self.record_state()
            return dict(already_initial=True)
        if clearance_z is not None and self.current()[2, 3] < clearance_z - 0.5:
            target = self.current()
            target[2, 3] = clearance_z
            with self.contacts("source_tool", self.profile):
                self.line(target, "startup_clearance")
        planning_evaluations = []
        return_timings = []
        return_records = []
        measure_return = (self.side == "left" and getattr(self, "unload_cache", None)
                          and self.unload_cache.active is not None)
        for index, waypoint in enumerate(return_waypoints(self.joints(), home)):
            route = self.motion_route()
            prepare_started = time.monotonic() if measure_return else 0
            planned = []
            def planner():
                planned.append(True)
                left = getattr(self, "left_plans", None)
                if left is not None:
                    return left.joint(f"{stage}_{index}", waypoint,
                                      lambda: self.motion.plan_joint_goal(waypoint))
                return self.motion.plan_joint_goal(waypoint)
            if route is not None:
                trajectory, target = route.joint(f"{stage}_{index}", waypoint, planner)
            else:
                trajectory, target = planner()
            prepare_s = time.monotonic() - prepare_started if measure_return else 0
            planning_evaluations.append(dict(segment=index, candidates=copy.deepcopy(
                getattr(self.motion, "joint_goal_candidate_evaluations", []) if planned else [])))
            execute_started = time.monotonic() if measure_return else 0
            self.execute(trajectory, target, f"{stage}_{index}")
            if clearance_z is None and cache is not None and cache.enabled():
                from .pick_shortcuts import snapshot
                return_records.append(snapshot(self, trajectory, target, f"{stage}_{index}"))
            return_timings.append(dict(segment=index, planning_called=bool(planned),
                                       prepare_and_validation_s=prepare_s,
                                       execute_and_feedback_s=time.monotonic() - execute_started if measure_return else 0))
        actual = self.joints()
        if max(abs(actual[n] - home[n]) for n in home) > 0.005:
            raise ValueError("recorded initial joint pose not reached")
        if self.side == "left":
            self.assert_open()
        self.record_state()
        if return_records:
            cache.store(return_records)
        details = dict(joints={n: actual[n] for n in home}, planning_evaluations=planning_evaluations)
        if self.side == "left" and getattr(self, "unload_cache", None) and self.unload_cache.active:
            details["segment_timings"] = return_timings
        return details

    def observe(self, kind, profile, frames=5):
        if not self.observe_client.wait_for_service(timeout_sec=3):
            raise ValueError("main camera observation service unavailable")
        request = Observe.Request(target=profile["id"] + "/" + kind, frames=frames, timeout_s=15.0)
        response = self.motion.wait(self.observe_client.call_async(request), 20)
        if not response.success:
            raise ConfigurationError(response.error_code, response.message)
        value = json.loads(response.snapshot_json)
        if value.get("profile_sha256") != digest(profile):
            raise ValueError(
                "camera and arm use different workpiece profiles; restart with one config directory"
            )
        age = self.node.get_clock().now().nanoseconds / 1e9 - value["image_stamp"]
        if not -0.05 <= age <= 2:
            raise ValueError("camera observation is stale or in the future")
        if response.observation.header.frame_id != self.base_frame:
            raise ValueError("camera observation base frame differs from motion base")
        return value

    def unload_start_return(self, profile):
        """Clear a low, open gripper before fresh Tag localization (which it can occlude)."""
        settings = profile["unload"]
        clearance = settings.get(
            "hover_tip_z_mm",
            self.table_z + settings["pickup_height_mm"] + settings.get("approach_clearance_mm", 0),
        )
        if self.current()[2, 3] < clearance - 0.5:
            target = self.current()
            target[2, 3] = clearance
            self.set_unload_speed(settings, "unload_retreat")
            with self.contacts("placed_tool", profile):
                self.line(target, "unload_start_clearance")
        return self.home(None, "return_home")

    def prepare_scene(self, profile, fixture, body):
        ids = self.ids(profile)
        existing = self.scene.read()
        if existing.robot_state.attached_collision_objects:
            raise ValueError("prepare requires no attached payload")
        collision_body, collision_size = self.collision_payload(profile, body)
        world = [
            self.scene.fixture(
                ids["fixture"],
                profile,
                fixture,
                self.table_z,
                self.configuration.asset_root,
            ),
            box(ids["source"], collision_body, collision_size, self.base_frame),
        ]
        # The current goal's explicit empty confirmation authorizes clearing its old placed model.
        if self.runner.report["execute"] and any(
            obj.id == ids["placed"] for obj in existing.world.collision_objects
        ):
            world.append(remove(ids["placed"], self.base_frame))
        self.scene.update(world)

    def plan_approach(self, profile, part):
        from k1_assembly.task_geometry import grasp_xy
        candidates, errors = [], []
        yaws = ([part["preferred_tool_yaw_deg"]] if "preferred_tool_yaw_deg" in part else
                [part["yaw_base_deg"] + 90, part["yaw_base_deg"] + 270])
        for yaw in yaws:
            target = tip_pose(
                grasp_xy(part, profile),
                (self.table_z + profile["pick_place"]["grasp_height_mm"]
                 if profile["id"] == "B" else profile["pick_place"]["hover_tip_z_mm"]), yaw
            )
            try:
                if profile["id"] == "B":
                    from .pick_shortcuts import plan_entry
                    trajectory = plan_entry(self, profile, target, lambda: self.plan_move(target))
                else:
                    trajectory = self.plan_move(target)
                score = sum(
                    np.abs(np.diff([p.positions for p in trajectory.points], axis=0)).ravel()
                )
                candidates.append((score, target, trajectory))
            except ValueError as exc:
                errors.append(str(exc))
        if not candidates:
            raise ValueError("no collision-free pickup orientation: " + "; ".join(errors))
        _, target, trajectory = min(candidates, key=lambda item: item[0])
        self.motion.save_plan(trajectory, self.runner.directory / "approach_plan.json")
        return target, trajectory

    def vertical_grasp_ik(self, profile, part, fixture):
        """Check vertical grasp at the configured contact, before any relay search."""
        from k1_assembly.task_geometry import grasp_xy
        from k1_motion.planning_sandbox import PlanningSandbox
        yaws, failures = [], []
        with PlanningSandbox(self) as sandbox:
            sandbox.clear_dynamic()
            self.prepare_scene(profile, fixture, part_body(part, profile, self.table_z))
            for yaw in [part["yaw_base_deg"] + 90, part["yaw_base_deg"] + 270]:
                grasp = tip_pose(grasp_xy(part, profile),
                                 self.table_z + profile["pick_place"]["grasp_height_mm"], yaw)
                hover = grasp.copy()
                hover[2, 3] = profile["pick_place"]["hover_tip_z_mm"]
                try:
                    with self.contacts("source_tool", profile):
                        self.motion.solve_ik(grasp)
                    self.motion.solve_ik(hover)
                    yaws.append(yaw)
                except IKUnavailable as error:
                    failures.append(dict(yaw_deg=yaw, reason=str(error)))
        if not yaws:
            raise IKUnavailable("vertical grasp/pregrasp has no admissible IK: " + json.dumps(failures))
        return yaws

    def plan_move(self, target):
        return self.motion.plan_near_current(target)

    def plan_rotation(self, target):
        from .placement_tilt import plan_rotation
        return plan_rotation(self, target)

    def rotate_placement(self, target, name):
        getattr(self, "set_motion_stage", lambda *args: None)(self.profile, name)
        from .placement_tilt import rotation_guard
        guard = rotation_guard(self.current(), target)
        def validator(path):
            return self.motion.audit_pose_path(path, guard)
        def planner():
            return self.left_path(name, target, lambda: self.plan_rotation(target), validator)
        route = self.motion_route()
        path = route.plan(name, target, planner, validator) if route is not None else planner()
        return self.execute(path, target, name, held=True, guard=guard)

    def plan_line(self, target):
        return self.motion.cartesian(target)

    def execute(self, trajectory, target, name, held=False, guard=None, on_motion_start=None):
        getattr(self, "set_motion_stage", lambda *args: None)(self.profile, name)
        self.runner.check_cancel()
        target = np.asarray(target, float)
        bounds = np.asarray(self.spec["workspace_mm"], float)
        if (
            target.shape != (4, 4)
            or not np.isfinite(target).all()
            or not np.allclose(target[3], [0, 0, 0, 1])
        ):
            raise ValueError("target must be a finite rigid 4x4 transform in mm")
        if (
            not np.allclose(target[:3, :3].T @ target[:3, :3], np.eye(3), atol=1e-5)
            or np.linalg.det(target[:3, :3]) < 0.99999
        ):
            raise ValueError("target orientation must be a proper rotation")
        if not np.all((target[:3, 3] >= bounds[0]) & (target[:3, 3] <= bounds[1])):
            raise ValueError("target is outside configured arm workspace")
        self.motion.save_plan(trajectory, self.runner.directory / (name + "_plan.json"))
        # Optimization itself has no physical side effect. Mark admission only
        # after the action controller has accepted the final trajectory.
        processing = self.cfg["execution"].get("trajectory_processing")
        if not processing:
            self.runner.motion_started()
        else:
            original_on_start = on_motion_start
            def on_motion_start():
                self.runner.motion_started()
                if original_on_start is not None:
                    original_on_start()
        left = getattr(self, "left_plans", None)
        if left is not None and name in ["lift", "relay_lift", "unload_lift"]:
            left.start(trajectory)
        processing = self.cfg["execution"].get("trajectory_processing")
        if processing:
            self.motion.final_contact_audit = None
            if name.startswith(("return_home_", "regrasp_final_return_")):
                role = "output" if self.runner.report.get("command") == "unload" else "placed"
                def audit_final(path):
                    from k1_motion.contact_scope import allowed_pairs
                    from .pick_shortcuts import audit_contacts
                    pairs = [(self.ids(self.profile)[role], link) for link in self.spec["touch_links"]]
                    if role == "placed":
                        pairs += [(self.ids(self.profile)["fixture"], link) for link in self.spec["fixture_contact_links"]]
                    with allowed_pairs(self.motion, self.node, pairs, enabled=False):
                        audit_contacts(self, [path], self.profile, entry=False, role=role)
                self.motion.final_contact_audit = audit_final
            self.motion.sent_trajectory_sink = lambda msg: self.motion.save_plan(msg, self.runner.directory / (name + "_sent.json"))
        self.motion.execute(
            trajectory,
            target,
            workspace_check=False,
            held_check=self.assert_held if held else None,
            pose_guard=guard,
            on_motion_start=on_motion_start,
        )
        self.record_state()
        if processing:
            trajectory = self.motion.last_sent_trajectory
            from .pick_shortcuts import snapshot
            self.final_trajectories[name] = snapshot(self, trajectory, target, name)
        cache = getattr(self, "finish_cache", None)
        if cache:
            cache.record(trajectory, target, name)
        unload = getattr(self, "unload_cache", None)
        if unload:
            unload.record(trajectory, target, name)
        fixed = getattr(self, "pick_return_cache", None)
        if fixed is not None and name == "release":
            fixed.record_descent(trajectory, target)
        return dict(actual_tip_mm=self.current().tolist())

    def motion_route(self):
        unload = getattr(self, "unload_cache", None)
        finish = getattr(self, "finish_cache", None)
        return (unload.active if unload and unload.active is not None else
                finish.active if finish else None)

    def left_path(self, name, target, planner, validator=None):
        left = getattr(self, "left_plans", None)
        path = left.take(name, target, validator) if left is not None else None
        return path if path is not None else planner()

    def move(self, target, name, held=False):
        getattr(self, "set_motion_stage", lambda *args: None)(self.profile, name)
        route = self.motion_route()
        def planner():
            return self.left_path(name, target, lambda: self.plan_move(target))
        trajectory = (route.plan(name, target, planner) if route is not None else planner())
        return self.execute(trajectory, target, name, held)

    def line(self, target, name, held=False, lift_guard=False, local_body=None, profile=None):
        getattr(self, "set_motion_stage", lambda *args: None)(profile or self.profile, name)
        if lift_guard:
            local_body, dimensions = self.collision_payload(profile, local_body)
        guard = (
            payload_guard(self.current(), local_body, dimensions, self.table_z)
            if lift_guard
            else None
        )
        route = self.motion_route()
        validator = (lambda path: self.motion.audit_pose_path(path, guard)) if guard else None
        def planner():
            return self.left_path(name, target, lambda: self.plan_line(target), validator)
        def planned():
            return route.plan(name, target, planner, validator) if route is not None else planner()
        fixed = getattr(self, "pick_return_cache", None)
        trajectory = (fixed.descent(target, planned, validator)
                      if fixed is not None and name == "release" else planned())
        if guard and route is None:
            self.motion.audit_pose_path(trajectory, guard)
        return self.execute(trajectory, target, name, held, guard)

    @contextmanager
    def contacts(self, mode, profile):
        ids = self.ids(profile)
        tools = self.spec["touch_links"]
        pairs = {
            "source_tool": [(ids["source"], tool) for tool in tools],
            "placed_tool": [(ids["placed"], tool) for tool in tools],
            "output_tool": [(ids["output"], tool) for tool in tools],
            "held_fixture": [(ids["held"], ids["fixture"])],
            "held_table": [(ids["held"], self.configuration.station["table_object_id"])],
        }[mode]
        if mode in ["held_fixture", "placed_tool"]:
            pairs += [(link, ids["fixture"]) for link in self.spec["fixture_contact_links"]]
        with allowed_pairs(self.motion, self.node, pairs):
            yield

    @contextmanager
    def fastening_contacts(self, profile):
        ids = self.ids(profile)
        pairs = [
            (link, ids[role])
            for link in self.spec["fixture_contact_links"]
            for role in ["fixture", "placed"]
        ]
        pairs.append((ids["placed"], ids["fixture"]))
        with allowed_pairs(self.motion, self.node, pairs):
            yield

    def attach(self, profile, local_body, source="source"):
        ids = self.ids(profile)
        local_body, dimensions = self.collision_payload(profile, local_body)
        self.scene.attach(
            ids["held"],
            ids[source],
            local_body,
            dimensions,
            self.spec["tool_link"],
            self.spec["touch_links"],
        )

    def detach(self, profile, local_body, destination):
        ids = self.ids(profile)
        local_body, dimensions = self.collision_payload(profile, local_body)
        body = self.current() @ local_body
        self.scene.detach(ids["held"], ids[destination], body, dimensions)
        if (destination == "placed" and "fixture" in self.runner.state
                and self.runner.report["execute"] and not getattr(self.motion, "planning_only", False)):
            self.unload_cache.remember_placement(profile, self.runner.state["fixture"], body)

    def collision_payload(self, profile, body):
        runner = getattr(self, "runner", None)
        envelope = getattr(runner, "state", {}).get("regrasp_collision_envelope")
        if envelope and runner.report.get("command") in ["pick_place", "regrasp"]:
            return np.asarray(body) @ np.array(envelope["offset"]), envelope["size_mm"]
        return np.asarray(body), profile["part"]["size_mm"]

    def assert_wide_end(self, profile, local_body):
        body = self.current() @ local_body
        actual = profile["part"]["physical_wide_axis_sign"] * body[:3, 1]
        yaw = np.radians(profile["pick_place"]["wide_end_world_yaw_deg"])
        wanted = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        error = np.degrees(np.arccos(np.clip(actual @ wanted, -1, 1)))
        if error > 2:
            raise ValueError(f"wide end differs from configured world direction by {error:.2f}deg")

    # ---- 继电器（USR-IO808）----
    def _relay_state_cb(self, channel):
        def callback(message):
            self.relay_states[channel] = bool(message.data)
            self.relay_stamps[channel] = time.monotonic()
        return callback

    def relay_freshness(self):
        """状态反馈多旧算过期；取三个发布周期且不小于 1s。"""
        return max(1.0, 3.0 / float(self.relay["state_rate_hz"]))

    def relay_channel(self, role):
        try:
            return self.relay_channels[role]
        except KeyError:
            raise ValueError("unknown relay channel role: " + str(role)) from None

    def relay_state(self, role, timeout=None):
        """返回一路的最新线圈状态；反馈过期/未收到时抛错（不得默认已断开）。"""
        channel = self.relay_channel(role)
        timeout = self.relay["state_timeout_s"] if timeout is None else timeout
        deadline = time.monotonic() + timeout
        while True:
            stamp = self.relay_stamps[channel]
            if self.relay_states[channel] is not None and (
                time.monotonic() - stamp <= self.relay_freshness()
            ):
                return self.relay_states[channel]
            if time.monotonic() >= deadline:
                raise ValueError(f"relay {channel} ({role}) state feedback missing")
            time.sleep(0.01)

    def publish_relay(self, role, seconds):
        """下发一路继电器指令：秒数 > 0 则吸合并保持该秒数，<= 0 立即断开。"""
        channel = self.relay_channel(role)
        if self.node.count_subscribers(f"/relay/ch{channel}") < 1:
            raise ConfigurationError("RELAY_OFFLINE", f"no subscriber on /relay/ch{channel}")
        message = Float32()
        message.data = float(seconds)
        self.relay_publishers[role].publish(message)
        record = dict(role=role, channel=channel, hold_s=float(seconds), issued_unix=time.time())
        if self.runner is not None:
            self.runner.report.setdefault("relay_commands", []).append(record)
        return record

    def wait_relay_state(self, role, expected, timeout=None, stage=""):
        """等一路反馈到达期望状态；超时视为失败（脉冲不能靠假设）。"""
        channel = self.relay_channel(role)
        timeout = self.relay["state_timeout_s"] if timeout is None else timeout
        deadline = time.monotonic() + timeout
        while True:
            stamp = self.relay_stamps[channel]
            if (
                self.relay_states[channel] is not None
                and time.monotonic() - stamp <= self.relay_freshness()
                and self.relay_states[channel] == expected
            ):
                return True
            if time.monotonic() >= deadline:
                wanted = "ON" if expected else "OFF"
                raise ValueError(
                    f"relay {channel} ({role}) did not reach {wanted}"
                    + (f" during {stage}" if stage else "")
                )
            time.sleep(0.01)

    def do_pulse(self, role, seconds):
        """吸合一路脉冲输出，等继电器节点内部计时到点自行断开，并实测通断时长。"""
        if not isinstance(seconds, (int, float)) or seconds <= 0:
            raise ValueError("relay pulse duration must be positive")
        issued = time.monotonic()
        self.publish_relay(role, seconds)
        self.wait_relay_state(role, True, stage=role)
        self.wait_relay_state(
            role, False, timeout=float(seconds) + self.relay["state_timeout_s"], stage=role
        )
        measured = time.monotonic() - issued
        result = dict(role=role, channel=self.relay_channel(role), hold_s=float(seconds),
                      measured_on_s=round(measured, 4))
        if self.runner is not None:
            self.runner.report.setdefault("relay_pulses", []).append(result)
        if measured < float(seconds) - 0.05:
            raise ValueError(
                f"relay {role} released after {measured:.3f}s, shorter than {seconds}s"
            )
        # 脉宽被拉长说明断开那一次写线圈重试过；气缸行程会跟着过头。
        # 阈值取 0.4 s：正常测量值已经包含一次 Modbus 事务的处理时间（约 0.18 s），
        # 留够余量才不会把网关的正常延迟误报成拖尾。
        # 只告警不中断：动作已经做完，中断只会把机械臂停在半途。
        if measured > float(seconds) + 0.4:
            result["late_release_s"] = round(measured - float(seconds), 4)
            print("RELAY_PULSE_LATE", json.dumps(result, ensure_ascii=False), flush=True)
        return result

    def tool_set(self, enabled, cleanup=False, hold_s=None):
        """开关电批（继电器单路）。ON 时给一个上限保持时间，失步时自动减电。"""
        context = uncancelled() if cleanup else _normal_context()
        with context:
            if enabled:
                self.runner.motion_started()
                hold = float(self.relay["tool_hold_s"] if hold_s is None else hold_s)
                record = self.publish_relay("screwdriver", hold)
                self.wait_relay_state("screwdriver", True, stage="screwdriver_on")
                self.tool_on_since = time.monotonic()
                return dict(record, state="ON")
            record = self.publish_relay("screwdriver", 0.0)
            self.wait_relay_state("screwdriver", False, stage="screwdriver_off")
            self.tool_on_since = None
            return dict(record, state="OFF")

    def hold_channels(self, roles, enabled, hold_s=None):
        """把若干路继电器打到指定电平并回读确认。

        用于必须与电批同进同出的通道（如退杆 ch4）：先吸合到位再让电批通电，
        电批断电后再释放，中间不回中间态。hold_s 是失步自断上限，与电批共用。
        """
        records = []
        for role in roles:
            if enabled:
                hold = float(self.relay["tool_hold_s"] if hold_s is None else hold_s)
                records.append(dict(self.publish_relay(role, hold), state="ON"))
                self.wait_relay_state(role, True, stage=role + "_on")
            else:
                records.append(dict(self.publish_relay(role, 0.0), state="OFF"))
                self.wait_relay_state(role, False, stage=role + "_off")
        return records

    def hold_tool_at_least(self, minimum_s):
        """电批至少通电 minimum_s：拧紧靠时间累积，下压到位就断电会拧不紧。"""
        if self.tool_on_since is None:
            raise ValueError("screwdriver is not verified ON")
        deadline = self.tool_on_since + float(minimum_s)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            if self.runner is not None:
                self.runner.check_cancel()
            time.sleep(min(0.05, remaining))
        return dict(
            minimum_s=float(minimum_s),
            energized_s=round(time.monotonic() - self.tool_on_since, 3),
        )

    def tool_off(self):
        """确保电批断开；已经确认断开时不再重复下发。

        每个脉冲阶段前后都会调用本方法，而继电器的一次写事务在节点内部锁中串行
        （最长一个 socket_timeout）。在下一次脉冲前两毫秒多发一条无用的断开指令，
        足以把那一路脉冲的 ON 回读挤出 state_timeout_s 的窗口。
        """
        try:
            if not self.relay_state("screwdriver"):
                return True
            self.publish_relay("screwdriver", 0.0)
            self.wait_relay_state("screwdriver", False, stage="screwdriver_off")
            return True
        except (ConfigurationError, ValueError):
            return False

    def require_tool_off(self):
        if not self.tool_off():
            raise ValueError("fastening requires verified screwdriver OFF")
        return True

    def fk_tool_pose(self, joints):
        """示教关节角 → tool_link 的 TCP 位姿（mm）；示教文件以关节角为准。"""
        request = GetPositionFK.Request()
        request.header.frame_id = self.base_frame
        request.fk_link_names = [self.spec["tool_link"]]
        request.robot_state = self.motion.state()
        state = request.robot_state.joint_state
        state.position = [joints.get(n, q) for n, q in zip(state.name, state.position)]
        if not self.motion.fk_client.wait_for_service(timeout_sec=3):
            raise ValueError("FK service unavailable")
        response = self.motion.wait(self.motion.fk_client.call_async(request), 5)
        if response.error_code.val != 1:
            raise ValueError("FK failed for taught pose")
        pose = response.pose_stamped[0].pose
        target = np.eye(4)
        target[:3, :3] = Rotation.from_quat(
            [pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w]
        ).as_matrix()
        target[:3, 3] = [pose.position.x * 1000, pose.position.y * 1000, pose.position.z * 1000]
        return target

    def standby_joints(self, settings):
        """打螺丝预备点示教（关节角为准），必须是本臂的七个关节。"""
        data = read_json(self.configuration.data_path(settings["standby_file"]))
        joints = data.get("joints_rad")
        if joints is None:
            joints = dict(zip(data["joint_names"], data["points"][0]["positions"]))
        if set(joints) != set(self.spec["joint_names"]):
            raise ValueError("standby teaching contains wrong arm joints")
        return joints

    def fastening_targets(self, settings):
        """预备点 TCP 位姿，以及两次竖直下压后的目标：align(d1) 与 drive(d1+d2)。"""
        target = self.fk_tool_pose(self.standby_joints(settings))
        align = target.copy()
        align[2, 3] -= settings["align_descent_mm"]
        drive = align.copy()
        drive[2, 3] -= settings["drive_descent_mm"]
        return dict(standby=target, align=align, drive=drive)

    def move_standby(self, settings):
        """初始位置 → 预备点：关节单调线性插值，避免空间里大幅扭转。

        先试关节线性（逐点碰撞检查 + 末端姿态变化率上限）；不通过才退回
        MoveIt 候选规划，并在报告里写明走了哪条路。
        """
        goal = self.standby_joints(settings)
        measured = self.joints()
        self.set_fastening_speed(settings, "standby_move")
        if max(abs(measured[n] - goal[n]) for n in goal) <= 0.005:
            self.record_state()
            return dict(already_at_standby=True, path="none")
        path = "joint_linear"
        try:
            trajectory, target = self.motion.joint_linear(goal)
        except ValueError as error:
            path = "moveit_fallback"
            print(
                "STANDBY_PLAN_FALLBACK",
                json.dumps(dict(reason=str(error)), ensure_ascii=False),
                flush=True,
            )
            trajectory, target = self.motion.plan_joint_goal(goal)
        details = self.execute(trajectory, target, "standby_move")
        details.update(path=path, standby_joints=goal)
        return details

    def lift_after_drive(self, settings):
        """拧紧后先竖直抬升，让批头脱离螺钉，再回拍照点。"""
        lift_mm = float(settings.get("after_drive_lift_mm", 20.0))
        self.set_fastening_speed(settings, "lift_raise")
        target = self.current()
        target[2, 3] += lift_mm
        details = self.line(target, "drive_lift") or {}
        details["lift_mm"] = lift_mm
        return details

    def do_fastening_pulse(self, settings, role):
        """送钉／上料脉冲：吸合、等继电器自断、再按需稳定延时。"""
        result = self.do_pulse(role, settings["pulse_s"][role])
        settle = float(settings.get("settle_s", 0.0))
        if settle > 0:
            time.sleep(settle)
        return result

    def monitor_standby_file(self, settings):
        """监测预备点示教文件，与打螺丝预备点同目录。"""
        return str(Path(settings["standby_file"]).with_name("monitor_standby.json"))

    def monitor_file(self, settings):
        """监测点（拍照点）示教文件，与打螺丝预备点同目录。"""
        return str(Path(settings["standby_file"]).with_name("monitor.json"))

    def _cartesian_teaching_pose(self, file_path):
        """读取 Cartesian 示教文件，返回规划 TCP（tool_link）下的 4x4 目标位姿。

        文件存 xyz(mm) + ZYX 欧拉角(deg)，欧拉角按 ZYX 固定轴（R = Rz*Ry*Rx），
        与 tools/check_right_pose.py 的 rpy_deg 输出一致。若文件声明了
        tool_link（如 rb2_tool 法兰），先按其与规划 TCP 的固定变换转换。
        """
        data = read_json(file_path)
        target = np.eye(4)
        target[:3, 3] = data["tcp_mm"]
        roll, pitch, yaw = np.radians(data["tcp_rpy_zyx_deg"])
        target[:3, :3] = (
            Rotation.from_euler("z", yaw).as_matrix()
            @ Rotation.from_euler("y", pitch).as_matrix()
            @ Rotation.from_euler("x", roll).as_matrix()
        )
        source_frame = data.get("tool_link")
        if source_frame and source_frame != self.spec["tool_link"]:
            target = target @ np.linalg.inv(self._link_offset(source_frame))
        return target

    def _link_offset(self, frame):
        """规划 TCP → 示教文件坐标系的固定变换（mm）。

        TF 的 lookup_transform(target, source) 返回 source 到 target 的变换，
        因此这里取的是 tool_link ← frame，用于把 frame 下的位姿换算到 tool_link。
        """
        deadline = time.monotonic() + 2.0
        while True:
            try:
                transform = self.motion.tf.lookup_transform(
                    self.spec["tool_link"], frame, rclpy.time.Time()
                )
                break
            except TransformException as error:
                if time.monotonic() > deadline:
                    raise ValueError(
                        f"no TF between {self.spec['tool_link']} and {frame}"
                    ) from error
                time.sleep(0.05)
        position = transform.transform.translation
        rotation = transform.transform.rotation
        offset = np.eye(4)
        offset[:3, :3] = Rotation.from_quat(
            [rotation.x, rotation.y, rotation.z, rotation.w]
        ).as_matrix()
        offset[:3, 3] = np.array([position.x, position.y, position.z]) * 1000
        return offset

    def monitor_standby_pose(self, settings):
        return self._cartesian_teaching_pose(
            self.configuration.data_path(self.monitor_standby_file(settings))
        )

    def move_monitor_standby(self, settings, name="monitor_standby_move"):
        """当前位 → 监测预备点：笛卡尔位姿规划。"""
        target = self.monitor_standby_pose(settings)
        if same_pose(self.current(), target):
            self.record_state()
            return dict(already_at_monitor_standby=True)
        self.set_fastening_speed(settings, name)
        return self.move(target, name)

    def monitor_pose(self, settings):
        return self._cartesian_teaching_pose(
            self.configuration.data_path(self.monitor_file(settings))
        )

    def move_monitor(self, settings):
        """抬回监测点（拍照点）：笛卡尔位姿规划。"""
        target = self.monitor_pose(settings)
        if same_pose(self.current(), target):
            self.record_state()
            return dict(already_at_monitor=True)
        self.set_fastening_speed(settings, "lift_raise")
        return self.move(target, "monitor_move")

    def _vision_detection_cb(self, message):
        self.vision_detection = message
        self.vision_stamp = time.monotonic()

    def trigger_vision(self, timeout_s=12.0):
        """向 /vision_1 发一次触发，等 /vision_detection 回包并打印检测结果。"""
        result = dict()
        if self.node.count_subscribers("/vision_1") < 1:
            print("VISION_OFFLINE: no subscriber on /vision_1", flush=True)
            return dict(flag=None, note="no vision trigger subscriber")
        before = self.vision_stamp
        self.vision_pub.publish(Empty())
        deadline = time.monotonic() + timeout_s
        while self.vision_stamp == before:
            if time.monotonic() >= deadline:
                print(
                    f"VISION_TIMEOUT: no /vision_detection within {timeout_s:.1f}s",
                    flush=True,
                )
                return dict(flag=None, note="vision detection timeout")
            time.sleep(0.02)
        data = list(self.vision_detection.data)
        flag = bool(data[0] >= 0.5) if len(data) >= 1 else False
        result_bool = bool(data[1] >= 0.5) if len(data) >= 2 else None
        confidence = float(data[2]) if len(data) >= 3 else None
        result.update(
            flag=int(flag),
            result=int(result_bool) if result_bool is not None else None,
            confidence=confidence,
        )
        print(
            "VISION_RESULT",
            json.dumps(result, ensure_ascii=False),
            flush=True,
        )
        return result

    def placed_body(self, profile):
        ids = self.ids(profile)
        objects = [
            obj for obj in self.scene.read().world.collision_objects if obj.id == ids["placed"]
        ]
        if len(objects) != 1 or len(objects[0].primitive_poses) != 1:
            raise ConfigurationError(
                "PLACED_MODEL_MISSING",
                f"{profile['id']}: missing verified placed model ({ids['placed']}). "
                "After a successful unload it becomes an output model. Run pick_place again, "
                "or manually seat the part at the configured fixture pose and use "
                "--command unload --fixture-loaded-confirmed --output-clear-confirmed. "
                "Do not use the confirmation for an empty fixture.",
            )
        return self.scene.body_pose(objects[0])

    def validate_unload_source(self, profile, manually_loaded):
        """Reject missing/attached payload state before opening or moving the arm."""
        if self.scene.read().robot_state.attached_collision_objects:
            raise ConfigurationError(
                "ATTACHED_PAYLOAD_PRESENT",
                "unload initialization requires no attached payload; inspect the stopped task",
            )
        if not manually_loaded:
            self.placed_body(profile)
        return dict(source="confirmed_manual_fixture" if manually_loaded else "scene")

    def prepare_unload_scene(self, profile, fixture, manually_loaded):
        """Fresh fixture pose plus scoped updates, under unload's output-clear confirmation."""
        existing = self.scene.read()
        if existing.robot_state.attached_collision_objects:
            raise ConfigurationError("ATTACHED_PAYLOAD_PRESENT", "cannot replace an attached payload")
        ids = self.ids(profile)
        body = (
            nominal_placed_body(fixture, profile, self.table_z)
            if manually_loaded else self.placed_body(profile)
        )
        # Validate before changing the scene; a stale fixture must not erase the old model.
        self.unload_targets(fixture, body, profile)
        world = [self.scene.fixture(
            ids["fixture"], profile, fixture, self.table_z, self.configuration.asset_root,
        )]
        present = {obj.id for obj in existing.world.collision_objects}
        if manually_loaded:
            world.append(box(ids["placed"], body, profile["part"]["size_mm"], self.base_frame))
            # The confirmed workpiece is in the fixture, not its previous source location.
            if ids["source"] in present:
                world.append(remove(ids["source"], self.base_frame))
        # --output-clear-confirmed is mandatory for every executed unload request.
        if ids["output"] in present:
            world.append(remove(ids["output"], self.base_frame))
        self.scene.update(world)
        return body

    def unload_targets(self, fixture, body, profile):
        return unload_poses(fixture, body, profile, self.table_z)


@contextmanager
def _normal_context():
    yield
