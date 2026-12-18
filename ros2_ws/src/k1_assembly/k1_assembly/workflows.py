"""One process-local stage implementation for every configured workpiece."""

import numpy as np

from .task_geometry import part_body, release_pose
from .placement_tilt import placement_targets, assert_body_orientation


PICK_PLACE_STAGES = (
    "startup_open",
    "start_return",
    "localize",
    "prepare_scene",
    "approach",
    "grasp",
    "lift",
    "transfer",
    "release",
    "retreat",
    "final_return",
)
UNLOAD_STAGES = (
    "validate_placed",
    "startup_open",
    "start_return",
    "locate_placed",
    "unload_approach",
    "unload_grasp",
    "unload_lift",
    "unload_transfer",
    "unload_release",
    "unload_return",
)
FASTEN_STAGES = (
    "monitor_standby_move",
    "stroke1",
    "stroke2",
    "screw_load",
    "standby_move",
    "align_descend",
    "rod_retract",
    "drive_screw",
    "drive_lift",
    "monitor_move",
    "vision_check",
    "monitor_standby_return",
)
# 螺丝机自动上料：这四路是脉冲（吸合固定秒数后继电器自断），电批是电平。
FASTEN_PULSE_ROLES = ("stroke1", "stroke2", "screw_load", "rod_retract")
# 打螺丝里会走的三个阶段。只有它们能单独配倍率：对准下探、边转边压、抬升
# 的速度差异很大，共用一个倍率会让拧紧那段永远偏慢。
FASTEN_SPEED_STAGES = ("align_descend", "drive_screw", "lift_raise")


def expected_phase_status(command, execute, automatic=False):
    if command == "prepare_scene":
        return "scene_prepared_no_motion"
    if command == "regrasp" and not execute:
        return "regrasp_planned_no_motion"
    if command == "pick_place" and not execute and automatic:
        return "pick_place_planned_no_motion"
    if not execute:
        return "dry_run_no_motion"
    if command in ["fasten_cycle", "move_pose"]:
        return "executed_and_verified"
    return "completed_and_returned"


def describe(profile, command):
    stages = {
        "pick_place": PICK_PLACE_STAGES,
        "prepare_scene": ("localize", "prepare_scene"),
        "unload": UNLOAD_STAGES,
        "fasten_cycle": FASTEN_STAGES,
        "move_pose": ("move_pose",),
    }[command]
    return dict(
        stages=list(stages),
        pick_place=profile["pick_place"],
        part=profile["part"],
        fixture=profile["fixture"],
        # 预览也要能看到拧紧工艺：下压量、四路脉冲秒数、电批保底通电时长。
        fastening=profile.get("fastening"),
        unload=profile.get("unload"),
    )




def pick_place(runtime, runner, profile, prepare_only=False):
    """Runtime owns ROS effects; runner owns checkpoints; profiles own geometry."""
    if profile.get("regrasp", {}).get("configured") and not prepare_only:
        from .regrasp import regrasp
        return regrasp(runtime, runner, profile, not runner.report["execute"])
    state = runner.state
    pick = profile["pick_place"]
    table = runtime.table_z

    def localize():
        part = runtime.observe("workpiece", profile)
        fixture = runtime.observe("fixture", profile)
        state.update(
            part=part, fixture=fixture, source_body=part_body(part, profile, table).tolist()
        )
        return dict(part=part, fixture=fixture)

    def prepare():
        runtime.prepare_scene(profile, state["fixture"], np.array(state["source_body"]))
        return dict(scene="prepared")

    if not prepare_only:
        runner.step("startup_open", lambda: runtime.startup_open(profile))
        runner.step("start_return", lambda: runtime.home(pick["hover_tip_z_mm"], "return_home"))
    runner.step("localize", localize)
    runner.step("prepare_scene", prepare)
    if prepare_only:
        runtime.plan_approach(profile, state["part"])
        return runner.complete("scene_prepared_no_motion")

    return finish_pick_place(runtime, runner, profile)


def finish_pick_place(runtime, runner, profile):
    cache = getattr(runtime, "finish_cache", None)
    if runner.state.get("picking_strategy") == "relay" and cache is not None:
        with cache.execution():
            return _finish_pick_place(runtime, runner, profile)
    return _finish_pick_place(runtime, runner, profile)


def _finish_pick_place(runtime, runner, profile):
    state = runner.state
    relay = state.get("picking_strategy") == "relay"
    if relay:
        from .regrasp_geometry import second_grasp_profile
        profile = second_grasp_profile(profile)
    pick = profile["pick_place"]
    table = runtime.table_z

    def speed(stage, legacy, descent=False):
        runtime.set_speed("regrasp_" + stage if relay else legacy, profile, descent=descent)

    def approach():
        speed("approach", "approach")
        known_staging = state["part"].get("localization_method") == "verified_robot_placement"
        entry_direct = False
        entry_fallback = None
        if state.get("picking_strategy") == "direct_vertical" or known_staging:
            plan = state["known_regrasp_plan"] if known_staging else state["direct_selection"]["plan"]
            target = np.array(plan["approach_target"])
            trajectory = runtime.direct_approach_plan
            entry_direct = plan.get("pick_shortcuts", {}).get("entry_direct", False)
            if profile["id"] == "B" and getattr(runtime, "supports_pick_shortcuts", False) and not entry_direct:
                from .configuration import ConfigurationError
                raise ConfigurationError("DIRECT_ENTRY_INVALID", "B requires a newly validated direct grasp plan")
            if not entry_direct:
                runtime.motion.verify_general_path(trajectory, target)
            cache = getattr(runtime, "finish_cache", None)
            if not (cache and cache.active):
                runtime.motion.trajectory_scales[id(trajectory)] = 0.05
        else:
            target, trajectory = runtime.plan_approach(profile, state["part"])
            entry_direct = profile["id"] == "B" and getattr(runtime, "supports_pick_shortcuts", False)
            if not entry_direct and getattr(runtime, "supports_pick_shortcuts", False):
                from .pick_shortcuts import plan_entry
                direct_target = target.copy()
                direct_target[2, 3] = table + pick["grasp_height_mm"]
                try:
                    direct_path = plan_entry(runtime, profile, direct_target,
                                             lambda: runtime.plan_move(direct_target))
                except ValueError as error:
                    entry_fallback = str(error)
                else:
                    target, trajectory, entry_direct = direct_target, direct_path, True
        if not known_staging:
            fresh = runtime.observe("workpiece", profile, frames=3)
            if (
                np.linalg.norm(np.array(fresh["position_base_mm"]) - state["part"]["position_base_mm"])
                > 2
                or abs((fresh["yaw_base_deg"] - state["part"]["yaw_base_deg"] + 180) % 360 - 180) > 2
            ):
                raise ValueError("workpiece moved during approach planning; a new cycle is required")
        if entry_direct:
            speed("grasp", "grasp", descent=True)
            from .pick_shortcuts import audit_contacts
            audit_contacts(runtime, [trajectory], profile, entry=True)
            with runtime.contacts("source_tool", profile):
                runtime.motion.verify_general_path(trajectory, target)
                runtime.execute(trajectory, target, "approach")
        else:
            runtime.execute(trajectory, target, "approach")
        state.setdefault("pick_shortcuts", {}).update(entry_direct=entry_direct,
                                                     entry_fallback=entry_fallback)
        state["hover"] = target.tolist()

    def grasp():
        speed("grasp", "grasp", descent=True)
        target = np.array(state["hover"])
        target[2, 3] = table + pick["grasp_height_mm"]
        with runtime.contacts("source_tool", profile):
            if not state.get("pick_shortcuts", {}).get("entry_direct"):
                runtime.line(target, "grasp")
            runtime.gripper(False)
            runtime.assert_held()
            local_body = np.linalg.inv(runtime.current()) @ np.array(state["source_body"])
            runtime.attach(profile, local_body)
        state["local_body"] = local_body.tolist()

    def lift():
        left = getattr(runtime, "left_plans", None)
        if left is not None:
            destination = release_pose(state["fixture"], np.array(state["local_body"]), profile, table)
            tilt = placement_targets(runtime, profile, destination, np.array(state["local_body"]))
            destination[2, 3] = pick["hover_tip_z_mm"]
            if tilt is not None:
                destination = tilt["hover"]
            left.offer("transfer", destination)
        speed("lift", "grasp")
        target = runtime.current()
        target[2, 3] = pick["hover_tip_z_mm"]
        with runtime.contacts("held_table", profile):
            runtime.line(
                target,
                "lift",
                held=True,
                lift_guard=True,
                local_body=np.array(state["local_body"]),
                profile=profile,
            )

    def transfer():
        speed("transfer", "place")
        target = release_pose(state["fixture"], np.array(state["local_body"]), profile, table)
        state["release"] = target.tolist()
        tilt = placement_targets(runtime, profile, target, np.array(state["local_body"]))
        target[2, 3] = pick["hover_tip_z_mm"]
        if tilt is not None:
            target = tilt["hover"]
            state["b_placement_tilt"] = {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                                          for k, v in tilt.items()}
        runtime.move(target, "transfer", held=True)
        if tilt is not None:
            assert_body_orientation(runtime, np.array(state["local_body"]),
                                    np.array(state["release"]), tilt["world_y_deg"])
        else:
            runtime.assert_wide_end(profile, np.array(state["local_body"]))

    def release():
        speed("release", "place", descent=True)
        tilt = state.get("b_placement_tilt")
        with runtime.contacts("held_fixture", profile):
            target = np.array(tilt["tilted_release"] if tilt is not None else state["release"])
            runtime.line(target, "release", held=True)
            if tilt is not None:
                assert_body_orientation(runtime, np.array(state["local_body"]),
                                        np.array(state["release"]), tilt["world_y_deg"])
            else:
                runtime.assert_wide_end(profile, np.array(state["local_body"]))
            runtime.gripper(True)
            runtime.detach(profile, np.array(state["local_body"]), "placed")

    def retreat():
        if profile["id"] == "B":
            if getattr(runtime, "supports_pick_shortcuts", False):
                if not runtime.prepare_pick_return(profile, "regrasp_final_return" if relay else "return_home"):
                    from .configuration import ConfigurationError
                    raise ConfigurationError("DIRECT_RETURN_INVALID", "B direct return failed validation; no ascent commanded")
            state.setdefault("pick_shortcuts", {})["return_direct"] = True
            return dict(direct_return_planned=True, ascent_skipped=True)
        if not state.get("b_placement_tilt") and getattr(runtime, "supports_pick_shortcuts", False):
            if runtime.prepare_pick_return(profile, "regrasp_final_return" if relay else "return_home"):
                return dict(direct_return_planned=True)
        speed("retreat", "place")
        target = runtime.current()
        target[2, 3] = pick["hover_tip_z_mm"]
        with runtime.contacts("placed_tool", profile):
            runtime.line(target, "retreat")

    for name, operation in [
        ("approach", approach),
        ("grasp", grasp),
        ("lift", lift),
        ("transfer", transfer),
        ("release", release),
        ("retreat", retreat),
        ("final_return", lambda: runtime.home(None, "regrasp_final_return" if relay else "return_home")),
    ]:
        runner.step(name, operation)
    return runner.complete()


def fasten_cycle(runtime, runner, profile):
    with runtime.fastening_contacts(profile):
        return _fasten_stages(runtime, runner, profile)


def _fasten_stages(runtime, runner, profile):
    """螺丝机自动上料：监测预备点 → 逐路送钉 → 预备点 → 下探对准 →
    退杆 → 拧紧下压 → 抬起 → 监测点拍照 → 回监测预备点。"""
    settings = profile["fastening"]
    runner.step("monitor_standby_move", lambda: runtime.move_monitor_standby(settings))

    def pulse(role):
        def operation():
            result = runtime.do_fastening_pulse(settings, role)
            return dict(relay=result, tool_off=runtime.require_tool_off())

        return operation

    for role in FASTEN_PULSE_ROLES[:3]:
        runner.step(role, pulse(role))

    runner.step("standby_move", lambda: runtime.move_standby(settings))
    targets = runtime.fastening_targets(settings)

    def align():
        runtime.set_fastening_speed(settings, "align_descend")
        trajectory = runtime.plan_line(targets["align"])
        # 下探了多少只能靠到位后的实际 TCP 核对：报告里不写这一项，
        # “一动没动”和“下探了 43mm”在报告上长得一模一样。
        details = dict(runtime.execute(trajectory, targets["align"], "align_descend") or {})
        details.update(tool_off=runtime.require_tool_off())
        return details

    runner.step("align_descend", align)
    runner.step("rod_retract", pulse("rod_retract"))

    def drive():
        runtime.set_fastening_speed(settings, "drive_screw", descent=True)
        trajectory = runtime.plan_line(targets["drive"])
        # 电批要等到轨迹被控制器接受、真正开始下压那一刻再通电：规划、工作区校验、
        # 读 speed_ratio 这几百毫秒里空转会把孔口刮花。启动失败时 execute 会取消
        # 这条轨迹；无论成败都在 finally 里断电并回读。
        # drive_hold_roles 里的通道（B 工件的退杆）跟电批同进同出：先吸合到位再
        # 通电，先断电再释放，否则推杆会在批头还在转的时候弹回去。
        companions = tuple(settings.get("drive_hold_roles") or ())
        operation_error = None
        held = None
        motion = {}

        def start_tool():
            runtime.hold_channels(companions, True)
            runtime.tool_set(True)

        try:
            motion = runtime.execute(
                trajectory, targets["drive"], "drive_screw", on_motion_start=start_tool
            ) or {}
            # 拧紧是时间过程：下压一到位就断电会拧不紧，至少通电配置的电批时长。
            held = runtime.hold_tool_at_least(settings.get("screwdriver_on_min_s", 0.0))
        except BaseException as error:
            operation_error = error
            raise
        finally:
            # 停转与释放两件事都要做到底：一个失败不能把另一个跳过。
            release_errors = []
            try:
                runtime.tool_set(False, cleanup=True)
            except BaseException as stop_error:
                release_errors.append(stop_error)
            try:
                runtime.hold_channels(companions, False)
            except BaseException as stop_error:
                release_errors.append(stop_error)
            if release_errors:
                if operation_error:
                    combined = RuntimeError(
                        f"{operation_error}; screwdriver/DO release not verified: "
                        f"{release_errors}"
                    )
                    combined.code = getattr(operation_error, "code", "TOOL_STOP_FAILED")
                    raise combined from operation_error
                raise release_errors[0]
        return {
            "tool_off": runtime.require_tool_off(),
            "tool_hold": held,
            "drive_hold_roles": list(companions),
            "actual_tip_mm": motion.get("actual_tip_mm"),
        }

    runner.step("drive_screw", drive)
    runner.step("drive_lift", lambda: runtime.lift_after_drive(settings))
    runner.step("monitor_move", lambda: runtime.move_monitor(settings))
    runner.step("vision_check", lambda: runtime.trigger_vision())
    runner.step("monitor_standby_return", lambda: runtime.move_monitor_standby(settings, name="monitor_standby_return"))
    return runner.complete("executed_and_verified")


def unload(runtime, runner, profile, fixture_loaded_confirmed=False):
    cache = getattr(runtime, "unload_cache", None)
    if cache is None:
        return _unload(runtime, runner, profile, fixture_loaded_confirmed)
    with cache.execution():
        return _unload(runtime, runner, profile, fixture_loaded_confirmed)


def _unload(runtime, runner, profile, fixture_loaded_confirmed=False):
    state = runner.state
    settings = profile["unload"]
    runner.step(
        "validate_placed",
        lambda: runtime.validate_unload_source(profile, fixture_loaded_confirmed),
    )
    runner.step("startup_open", lambda: runtime.startup_open(profile))
    runner.step("start_return", lambda: runtime.unload_start_return(profile))

    def locate():
        cache = getattr(runtime, "unload_cache", None)
        fixture, source = (cache.fixture(profile, fixture_loaded_confirmed) if cache else
                           (runtime.observe("fixture", profile), "fresh_observation"))
        body = runtime.prepare_unload_scene(profile, fixture, fixture_loaded_confirmed)
        local = runtime.unload_targets(fixture, body, profile)
        state.update(
            unload_targets={name: pose.tolist() for name, pose in local.items()},
            unload_source_body=body.tolist(),
            unload_fixture=fixture, unload_fixture_source=source,
            placed_model_source="confirmed_manual_fixture" if fixture_loaded_confirmed else "scene",
        )
        # This workflow returns directly after opening, without the old vertical retreat.
        state["unload_targets"].pop("unload_retreat", None)
        runtime.gripper(True)

    runner.step("locate_placed", locate)
    cache = getattr(runtime, "unload_cache", None)
    if cache is not None:
        cache.begin(profile, state)

    def move_target(name, line=False, held=False):
        runtime.set_unload_speed(settings, name)
        target = np.array(state["unload_targets"][name])
        left = getattr(runtime, "left_plans", None)
        if left is not None and name == "unload_lift":
            left.offer("unload_transfer", np.array(state["unload_targets"]["unload_transfer"]))
        return (
            runtime.line(target, name, held=held) if line else runtime.move(target, name, held=held)
        )

    runner.step("unload_approach", lambda: move_target("unload_approach"))

    def grasp():
        with runtime.contacts("placed_tool", profile):
            move_target("unload_grasp", line=True)
            runtime.gripper(False)
            runtime.assert_held()
            local = np.linalg.inv(runtime.current()) @ np.array(state["unload_source_body"])
            runtime.attach(profile, local, source="placed")
            state["local_body"] = local.tolist()

    runner.step("unload_grasp", grasp)
    with runtime.contacts("held_fixture", profile):
        runner.step("unload_lift", lambda: move_target("unload_lift", line=True, held=True))
    runner.step("unload_transfer", lambda: move_target("unload_transfer", held=True))

    def release():
        with runtime.contacts("held_table", profile):
            move_target("unload_release", line=True, held=True)
            runtime.gripper(True)
            runtime.detach(profile, np.array(state["local_body"]), "output")

    runner.step("unload_release", release)
    runner.step("unload_return", lambda: runtime.home(None, "return_home"))
    return runner.complete()
