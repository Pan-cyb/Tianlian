"""Sampled tilted grasp followed by direct placement or table staging and regrasp."""

import copy
import json
import numpy as np
from scipy.spatial.transform import Rotation

from .placement_tilt import placement_targets, assert_body_orientation
from .checkpoint_runner import atomic_json
from .configuration import ConfigurationError, read_json
from .regrasp_geometry import (
    candidates, collision_envelope, relay_targets, staged_observation, second_grasp_profile,
    direct_fixture_targets,
)
from .task_geometry import grasp_xy, part_body, release_pose, return_waypoints, tip_pose


REGRASP_STAGES = (
    "startup_open", "start_return", "localize", "choose_strategy", "relay_plan", "prepare_scene",
    "relay_approach", "relay_grasp", "relay_lift", "relay_transfer", "relay_release",
    "relay_retreat", "relay_prepare_regrasp", "relay_prepare_scene",
    "regrasp_plan", "approach", "grasp", "lift", "transfer", "release", "retreat", "final_return",
)


def home_values(runtime):
    data = read_json(runtime.configuration.data_path(runtime.spec["home_file"]))
    return data.get("joints_rad") or dict(zip(data["joint_names"], data["points"][0]["positions"]))


def plan_vertical_finish(runtime, profile, fixture, part, segment, home, yaw):
    from k1_motion.trajectory_policy import payload_guard
    if part.get("localization_method") == "verified_robot_placement":
        profile = second_grasp_profile(profile)
    body = part_body(part, profile, runtime.table_z)
    runtime.prepare_scene(profile, fixture, body)
    hover = tip_pose(grasp_xy(part, profile), profile["pick_place"]["hover_tip_z_mm"], yaw)
    grasp = hover.copy()
    grasp[2, 3] = runtime.table_z + profile["pick_place"]["grasp_height_mm"]
    shortcuts = dict(entry_direct=False, return_direct=False, fallbacks=[])
    if getattr(runtime, "supports_pick_shortcuts", False):
        try:
            segment("approach", grasp, contact_entry=True)
            shortcuts["entry_direct"] = True
        except ValueError as error:
            if profile["id"] == "B":
                raise ConfigurationError("DIRECT_ENTRY_INVALID", "B direct grasp path failed validation; no hover/descent fallback") from error
            shortcuts["fallbacks"].append(dict(stage="approach", reason=str(error)))
    if not shortcuts["entry_direct"]:
        segment("approach", hover)
    with runtime.contacts("source_tool", profile):
        if not shortcuts["entry_direct"]:
            segment("grasp", grasp, True)
        local = np.linalg.inv(runtime.current()) @ body
        runtime.attach(profile, local)
    with runtime.contacts("held_table", profile):
        collision_local, dimensions = runtime.collision_payload(profile, local)
        guard = payload_guard(runtime.current(), collision_local, dimensions, runtime.table_z)
        segment("lift", hover, True, guard)
    release = release_pose(fixture, local, profile, runtime.table_z)
    destination = release.copy()
    destination[2, 3] = profile["pick_place"]["hover_tip_z_mm"]
    tilt = (placement_targets(runtime, profile, release, local)
            if getattr(runtime, "supports_b_placement_tilt", False) else None)
    segment("transfer", tilt["hover"] if tilt is not None else destination)
    with runtime.contacts("held_fixture", profile):
        segment("release", tilt["tilted_release"] if tilt is not None else release, True)
        runtime.detach(profile, local, "placed")
    if profile["id"] == "B":
        home("final_return_", shortcut=getattr(runtime, "supports_pick_shortcuts", False))
        shortcuts["return_direct"] = True
    elif tilt is None and getattr(runtime, "supports_pick_shortcuts", False):
        try:
            home("final_return_", shortcut=True)
            shortcuts["return_direct"] = True
        except ValueError as error:
            shortcuts["fallbacks"].append(dict(stage="final_return", reason=str(error)))
    if not shortcuts["return_direct"]:
        runtime.pick_return_preflight = None
        with runtime.contacts("placed_tool", profile):
            segment("retreat", tilt["hover"] if tilt is not None else destination, True)
        home("final_return_")
    return shortcuts


def plan_regrasp(runtime, profile, part, fixture, tilted_only=False):
    """Plan the full configured tilted route, including placement and home, before grasping."""
    from k1_motion.planning_sandbox import PlanningSandbox
    from k1_motion.trajectory_policy import payload_guard
    from k1_motion.planning_scene import remove

    bounds = np.asarray(runtime.spec["workspace_mm"], float)
    source = part_body(part, profile, runtime.table_z)
    errors = []
    runtime.runner.state["regrasp_search_errors"] = errors
    initial_envelope = collision_envelope(part, profile, runtime.table_z)
    runtime.runner.state["regrasp_collision_envelope"] = initial_envelope
    cache = getattr(runtime, "finish_cache", None)
    if cache is not None:
        cache.preflight = None
    direct = profile["regrasp"].get("tilted_transfer_mode") == "direct_to_fixture"
    with PlanningSandbox(runtime) as sandbox:
        for index, candidate in enumerate(candidates(part, profile, runtime.table_z)):
            if tilted_only and abs(candidate["tilt_deg"]) < 1e-6:
                continue
            runtime.runner.check_cancel()
            flips = [None]
            if not direct:
                predicted = staged_observation(fixture, profile, runtime.table_z)
                trial_targets = relay_targets(candidate, fixture, profile, runtime.table_z)
                flips = sorted([0, 180], key=lambda flip: Rotation.from_matrix(
                    trial_targets["relay_hover"][:3, :3].T @ tip_pose(
                        predicted["position_base_mm"][:2], profile["pick_place"]["hover_tip_z_mm"],
                        predicted["yaw_base_deg"] + 90 + flip,
                    )[:3, :3],
                ).magnitude())
                cache = getattr(runtime, "finish_cache", None)
                if cache is not None:
                    # Prefer the already executed vertical branch over a new IK branch.
                    flips.sort(key=lambda flip: not bool(cache.route(
                        profile, fixture, predicted["yaw_base_deg"] + 90 + flip).cached))
            for second_flip in flips:
                sandbox.reset()
                runtime.runner.state["regrasp_collision_envelope"] = initial_envelope
                dynamic = {runtime.ids()[role] for role in ("source", "held", "placed", "output")}
                old = [remove(obj.id, runtime.base_frame)
                       for obj in runtime.scene.read().world.collision_objects if obj.id in dynamic]
                if old:
                    runtime.scene.update(old)
                runtime.prepare_scene(profile, fixture, source)
                route = []
                prepared = {}
                finish_route = None
                active_segment = "relay_approach"

                def segment(name, target, linear=False, guard=None, contact_entry=False, rotation=False):
                    getattr(runtime, "set_motion_stage", lambda *args: None)(profile, name)
                    if rotation:
                        from .placement_tilt import rotation_guard
                        guard = rotation_guard(runtime.current(), target)
                    nonlocal active_segment
                    active_segment = name
                    if np.any(target[:3, 3] < bounds[0]) or np.any(target[:3, 3] > bounds[1]):
                        raise ValueError(name + " is outside configured workspace")
                    def uncached_planner():
                        return (runtime.plan_rotation(target) if rotation else
                                runtime.plan_line(target) if linear else runtime.plan_move(target))
                    def planner():
                        fixed = getattr(runtime, "pick_return_cache", None)
                        return (fixed.descent(target, uncached_planner)
                                if fixed is not None and name == "release" else uncached_planner())
                    if contact_entry:
                        from .pick_shortcuts import plan_entry
                        trajectory = plan_entry(runtime, profile, target, lambda: (
                            finish_route.approach(target, planner, direct=True)
                            if finish_route is not None else planner()))
                    elif finish_route is not None:
                        validator = (lambda path: runtime.motion.audit_pose_path(path, guard)) if guard else None
                        trajectory = (finish_route.approach(target, planner) if name == "approach"
                                      else finish_route.plan(name, target, planner, validator))
                    else:
                        trajectory = planner()
                    if guard and finish_route is None:
                        runtime.motion.audit_pose_path(trajectory, guard)
                    if getattr(runtime, "left_plans", None) is not None:
                        from .left_plans import remember
                        remember(runtime, prepared, name, trajectory, target)
                    route.append((name, copy.deepcopy(trajectory), target.copy()))
                    sandbox.advance(trajectory)

                def home(prefix, shortcut=False):
                    nonlocal active_segment
                    active_segment = prefix
                    if shortcut:
                        from .pick_shortcuts import plan_return, restore
                        records = plan_return(runtime, profile, prefix, route=finish_route)
                        for record in records:
                            path = restore(runtime, record)
                            route.append((record["name"], copy.deepcopy(path), record["target"].copy()))
                            sandbox.advance(path)
                        runtime.pick_return_preflight = records
                        return
                    for i, waypoint in enumerate(return_waypoints(runtime.joints(), home_values(runtime))):
                        if finish_route is not None:
                            trajectory, target = finish_route.joint(
                                prefix + str(i), waypoint, lambda: runtime.motion.plan_joint_goal(waypoint))
                        else:
                            trajectory, target = runtime.motion.plan_joint_goal(waypoint)
                        if getattr(runtime, "left_plans", None) is not None:
                            from .left_plans import remember
                            remember(runtime, prepared, prefix + str(i), trajectory, target)
                        route.append((prefix + str(i), copy.deepcopy(trajectory), target.copy()))
                        sandbox.advance(trajectory)

                try:
                    entry_direct = False
                    entry_fallback = None
                    if getattr(runtime, "supports_pick_shortcuts", False):
                        try:
                            segment("relay_approach", candidate["grasp"], contact_entry=True)
                            entry_direct = True
                        except ValueError as error:
                            if profile["id"] == "B":
                                raise ConfigurationError("DIRECT_ENTRY_INVALID", "B regrasp entry must reach grasp directly") from error
                            entry_fallback = str(error)
                    if not entry_direct:
                        segment("relay_approach", candidate["approach"])
                    with runtime.contacts("source_tool", profile):
                        if not entry_direct:
                            segment("relay_grasp", candidate["grasp"], True)
                        runtime.attach(profile, candidate["local_body"])
                    with runtime.contacts("held_table", profile):
                        collision_local, dimensions = runtime.collision_payload(profile, candidate["local_body"])
                        guard = payload_guard(runtime.current(), collision_local, dimensions, runtime.table_z)
                        segment("relay_lift", candidate["lift"], True, guard)
                    finish = {}
                    if direct:
                        targets = direct_fixture_targets(candidate["local_body"], fixture, profile, runtime.table_z)
                        tilt = placement_targets(runtime, profile, targets["direct_release"], candidate["local_body"])
                        segment("tilted_transfer", tilt["hover"] if tilt is not None else targets["direct_hover"])
                        with runtime.contacts("held_fixture", profile):
                            segment("tilted_release", tilt["tilted_release"] if tilt is not None else targets["direct_release"], True)
                            runtime.detach(profile, candidate["local_body"], "placed")
                        return_direct = False
                        if profile["id"] == "B":
                            home("final_return_", shortcut=getattr(runtime, "supports_pick_shortcuts", False))
                            return_direct = True
                        elif tilt is None and getattr(runtime, "supports_pick_shortcuts", False):
                            try:
                                home("final_return_", shortcut=True)
                                return_direct = True
                            except ValueError:
                                runtime.pick_return_preflight = None
                        if not return_direct:
                            with runtime.contacts("placed_tool", profile):
                                segment("tilted_retreat", tilt["hover"] if tilt is not None else targets["direct_hover"], True)
                            home("final_return_")
                        finish["return_direct"] = return_direct
                    else:
                        targets = relay_targets(candidate, fixture, profile, runtime.table_z)
                        segment("relay_transfer", targets["relay_hover"])
                        segment("relay_release", targets["relay_release"], True)
                        runtime.detach(profile, candidate["local_body"], "source")
                        with runtime.contacts("source_tool", profile):
                            segment("relay_retreat", targets["relay_hover"], True)
                        predicted = staged_observation(fixture, profile, runtime.table_z)
                        yaw = predicted["yaw_base_deg"] + 90 + second_flip
                        cache = getattr(runtime, "finish_cache", None)
                        if cache is not None:
                            finish_route = cache.route(profile, fixture, yaw)
                        vertical_shortcuts = plan_vertical_finish(runtime, profile, fixture, predicted, segment, home, yaw)
                        finish = dict(second_yaw_deg=yaw, second_flip=second_flip,
                                      vertical_shortcuts=vertical_shortcuts)
                        if finish_route is not None:
                            finish["finish_cache"] = cache.report(finish_route)
                    selection = dict(
                        candidate_index=index, keypoint=candidate["keypoint"],
                        tilt_deg=candidate["tilt_deg"], tilt_axis=candidate["tilt_axis"],
                        grasp_height_mm=candidate["grasp_height_mm"],
                        yaw_deg=candidate["yaw_deg"], **finish,
                        **{k:candidate[k].tolist() for k in ["approach", "grasp", "lift", "local_body"]},
                        **{k:v.tolist() for k,v in targets.items()},
                        entry_direct=entry_direct, entry_fallback=entry_fallback,
                        planned_stages=[name for name, _, _ in route],
                        rejected_candidates=errors,
                    )
                    if entry_direct:
                        selection["approach"] = candidate["grasp"].tolist()
                    for name, trajectory, _ in route:
                        runtime.motion.save_plan(trajectory, runtime.runner.directory / (name+"_preflight.json"))
                    atomic_json(runtime.runner.directory / "regrasp_selection.json", selection)
                    runtime.regrasp_approach_plan = copy.deepcopy(route[0][1])
                    left = getattr(runtime, "left_plans", None)
                    if left is not None:
                        left.commit(prepared)
                    if finish_route is not None:
                        cache.preflight = finish_route
                    return selection
                except ValueError as exc:
                    errors.append(dict(candidate=index, keypoint=candidate["keypoint"],
                                       tilt_deg=candidate["tilt_deg"], second_flip=second_flip,
                                       grasp_height_mm=candidate["grasp_height_mm"],
                                       failed_stage=active_segment,
                                       error_code=getattr(exc, "code", "PATH_INVALID"), reason=str(exc)))
                    if active_segment.startswith("relay_"):
                        break  # Changing the second grasp cannot fix a failed first half.
    code = "NO_DIRECT_TILTED_PATH" if direct else "NO_REGRASP_PATH"
    atomic_json(runtime.runner.directory / "regrasp_search_errors.json", errors)
    raise ConfigurationError(code, f"no complete collision-free tilted-grasp route after {len(errors)} evaluations; "
                             "see regrasp_search_errors.json in the arm report directory")


def verify_fresh_finish(runtime, profile, part, fixture, yaw):
    """Check the complete vertical finish from the current or known placed pose."""
    from k1_motion.planning_sandbox import PlanningSandbox
    bounds = np.asarray(runtime.spec["workspace_mm"], float)
    names = []
    first = []
    prepared = {}
    cache = getattr(runtime, "finish_cache", None)
    route = (cache.route(profile, fixture, yaw) if cache is not None and
             part.get("localization_method") == "verified_robot_placement" else None)
    with PlanningSandbox(runtime) as sandbox:
        sandbox.clear_dynamic()
        def segment(name, target, linear=False, guard=None, contact_entry=False, rotation=False):
            getattr(runtime, "set_motion_stage", lambda *args: None)(profile, name)
            if rotation:
                from .placement_tilt import rotation_guard
                guard = rotation_guard(runtime.current(), target)
            if np.any(target[:3, 3] < bounds[0]) or np.any(target[:3, 3] > bounds[1]):
                raise ValueError(name + " outside workspace")
            def uncached_planner():
                return (runtime.plan_rotation(target) if rotation else
                                runtime.plan_line(target) if linear else runtime.plan_move(target))
            def planner():
                fixed = getattr(runtime, "pick_return_cache", None)
                return (fixed.descent(target, uncached_planner)
                        if fixed is not None and name == "release" else uncached_planner())
            if contact_entry:
                from .pick_shortcuts import plan_entry
                trajectory = plan_entry(runtime, profile, target, lambda: (
                    route.approach(target, planner, direct=True) if route is not None else planner()))
            elif route is not None:
                validator = (lambda path: runtime.motion.audit_pose_path(path, guard)) if guard else None
                trajectory = (route.approach(target, planner) if name == "approach"
                              else route.plan(name, target, planner, validator))
            else:
                trajectory = planner()
            if name == "approach":
                first.append((copy.deepcopy(trajectory), target.copy()))
            if guard and route is None:
                runtime.motion.audit_pose_path(trajectory, guard)
            if getattr(runtime, "left_plans", None) is not None:
                from .left_plans import remember
                remember(runtime, prepared, name, trajectory, target)
            names.append(name)
            sandbox.advance(trajectory)

        def home(prefix, shortcut=False):
            if shortcut:
                from .pick_shortcuts import plan_return, restore
                records = plan_return(runtime, profile, prefix, route=route)
                for record in records:
                    sandbox.advance(restore(runtime, record))
                runtime.pick_return_preflight = records
                names.append(prefix)
                return
            for index, waypoint in enumerate(return_waypoints(runtime.joints(), home_values(runtime))):
                if route is not None:
                    trajectory, target = route.joint(
                        prefix + str(index), waypoint, lambda: runtime.motion.plan_joint_goal(waypoint))
                else:
                    trajectory, target = runtime.motion.plan_joint_goal(waypoint)
                if getattr(runtime, "left_plans", None) is not None:
                    from .left_plans import remember
                    remember(runtime, prepared, prefix + str(index), trajectory, target)
                sandbox.advance(trajectory)
            names.append(prefix)

        shortcuts = plan_vertical_finish(runtime, profile, fixture, part, segment, home, yaw)
    left = getattr(runtime, "left_plans", None)
    if left is not None:
        left.commit(prepared)
    runtime.direct_approach_plan, target = first[0]
    if route is not None:
        runtime.direct_approach_plan = route.restore(route.planned["approach"])
        cache.pending = route
        runtime.runner.state["regrasp_finish_cache"] = cache.report(route)
    return dict(planned_stages=names, approach_target=target.tolist(), pick_shortcuts=shortcuts)


def regrasp(runtime, runner, profile, prepare_only=False):
    state = runner.state
    if not prepare_only:
        runner.step("startup_open", lambda: runtime.startup_open(profile))
        runner.step("start_return", lambda: runtime.home(profile["pick_place"]["hover_tip_z_mm"], "regrasp_start_return"))

    def localize():
        part = runtime.observe("workpiece", profile)
        fixture = runtime.observe("fixture", profile)
        state.update(part=part, fixture=fixture,
                     source_body=part_body(part, profile, runtime.table_z).tolist())
        return dict(part=part, fixture=fixture)

    runner.step("localize", localize)

    def decide():
        from .pick_strategy import choose_strategy
        decision = choose_strategy(runtime, profile, state["part"], state["fixture"],
                                   verify_fresh_finish, plan_regrasp)
        state["strategy_decision"] = decision
        state["picking_strategy"] = decision["strategy"]
        selection = decision.get("selection", {})
        summary = dict(strategy=decision["strategy"], **{
            key: selection[key] for key in ["candidate_index", "keypoint", "tilt_deg", "tilt_axis",
                                           "grasp_height_mm", "yaw_deg", "planned_stages"] if key in selection
        })
        if decision["strategy"] == "direct_vertical":
            summary.update(tilt_deg=0.0, yaw_deg=decision["yaw_deg"],
                           grasp_height_mm=profile["pick_place"]["grasp_height_mm"])
        print("GRASP_SELECTED", json.dumps(summary, ensure_ascii=False), flush=True)
        runner.feedback("selected_candidate", json.dumps(summary, ensure_ascii=False))
        return decision

    runner.step("choose_strategy", decide)
    decision = state["strategy_decision"]
    preview_status = ("pick_place_planned_no_motion" if runner.report["command"] == "pick_place"
                      else "regrasp_planned_no_motion")
    if decision["strategy"] == "direct_vertical":
        state["direct_selection"] = decision
        state["part"]["preferred_tool_yaw_deg"] = decision["yaw_deg"]
        if prepare_only:
            return runner.complete(preview_status)
        runner.step("prepare_scene", lambda: runtime.prepare_scene(profile, state["fixture"], np.array(state["source_body"])))
        from .workflows import finish_pick_place
        return finish_pick_place(runtime, runner, profile)
    state["regrasp_selection"] = decision["selection"]
    runner.step("relay_plan", lambda: state["regrasp_selection"])
    if prepare_only:
        return runner.complete(preview_status)
    direct = decision["strategy"] == "direct_tilted"
    if not direct and not runner.report.get("staging_clear_confirmed"):
        raise ConfigurationError("CONFIRMATION_REQUIRED", "relay selected: staging_clear_confirmed must be true")
    selection = state["regrasp_selection"]
    runner.step("prepare_scene", lambda: runtime.prepare_scene(profile, state["fixture"], np.array(state["source_body"])))

    def approach():
        fresh = runtime.observe("workpiece", profile, frames=5)
        point = selection["keypoint"]
        before = state["part"]["keypoints_base_mm"][point]
        after = fresh["keypoints_base_mm"][point]
        if (np.linalg.norm(np.asarray(before) - after) > 2 or
            abs((fresh["yaw_base_deg"]-state["part"]["yaw_base_deg"]+180)%360-180) > 2):
            raise ValueError("workpiece moved during complete-route planning; start a new cycle")
        runtime.set_speed("relay_approach", profile)
        trajectory = runtime.regrasp_approach_plan
        target = np.array(selection["approach"])
        runtime.motion.trajectory_scales[id(trajectory)] = 0.05
        if selection.get("entry_direct"):
            runtime.set_speed("relay_grasp", profile, descent=True)
            from .pick_shortcuts import audit_contacts
            audit_contacts(runtime, [trajectory], profile, entry=True)
            with runtime.contacts("source_tool", profile):
                runtime.motion.verify_general_path(trajectory, target)
                return runtime.execute(trajectory, target, "relay_approach")
        runtime.motion.verify_general_path(trajectory, target)
        return runtime.execute(trajectory, target, "relay_approach")

    def grasp():
        runtime.set_speed("relay_grasp", profile, descent=True)
        with runtime.contacts("source_tool", profile):
            if not selection.get("entry_direct"):
                runtime.line(np.array(selection["grasp"]), "relay_grasp")
            runtime.gripper(False)
            runtime.assert_held()
            local = np.linalg.inv(runtime.current()) @ np.array(state["source_body"])
            runtime.attach(profile, local)
            state["relay_local_body"] = local.tolist()
            # Closed-loop endpoint tolerance may shift the inferred local transform slightly.
            predicted = np.array(selection["local_body"])
            angle = np.degrees(Rotation.from_matrix(predicted[:3, :3].T @ local[:3, :3]).magnitude())
            if np.linalg.norm(local[:3, 3]-predicted[:3, 3]) > 2 or angle > 1:
                raise ValueError("actual grasp differs from preflight geometry by more than 2mm/1deg")
        state["relay_local_body"] = local.tolist()
        targets = (direct_fixture_targets(local, state["fixture"], profile, runtime.table_z) if direct
                   else relay_targets(dict(local_body=local), state["fixture"], profile, runtime.table_z))
        state["relay_targets"] = {k:v.tolist() for k,v in targets.items()}

    def lift():
        left = getattr(runtime, "left_plans", None)
        if left is not None:
            name = "tilted_transfer" if direct else "relay_transfer"
            key = "direct_hover" if direct else "relay_hover"
            destination = np.array(state["relay_targets"][key])
            if direct:
                tilt = placement_targets(runtime, profile, np.array(state["relay_targets"]["direct_release"]),
                                         np.array(state["relay_local_body"]))
                if tilt is not None:
                    destination = tilt["hover"]
            left.offer(name, destination)
        runtime.set_speed("relay_lift", profile)
        target = runtime.current()
        target[2, 3] = selection["lift"][2][3]
        with runtime.contacts("held_table", profile):
            return runtime.line(target, "relay_lift", held=True, lift_guard=True,
                                local_body=np.array(state["relay_local_body"]), profile=profile)

    def transfer():
        runtime.set_speed("relay_transfer", profile)
        return runtime.move(np.array(state["relay_targets"]["relay_hover"]), "relay_transfer", held=True)

    def release():
        runtime.set_speed("relay_release", profile, descent=True)
        runtime.line(np.array(state["relay_targets"]["relay_release"]), "relay_release", held=True)
        runtime.gripper(True)
        runtime.detach(profile, np.array(state["relay_local_body"]), "source")

    def retreat():
        runtime.set_speed("relay_retreat", profile)
        with runtime.contacts("source_tool", profile):
            return runtime.line(np.array(state["relay_targets"]["relay_hover"]), "relay_retreat")

    def prepare_known_regrasp():
        verified = {s["name"] for s in runner.report["stages"] if s["status"] == "verified"}
        if not {"relay_release", "relay_retreat"} <= verified:
            raise ConfigurationError("RECOVERY_REQUIRED", "known staging pose requires verified release and retreat")
        runtime.assert_open()
        part = staged_observation(state["fixture"], profile, runtime.table_z)
        body = part_body(part, profile, runtime.table_z)
        part["preferred_tool_yaw_deg"] = selection["second_yaw_deg"]
        state.update(part=part, source_body=body.tolist())
        return dict(part=part, source="verified placement geometry, no camera observation")

    def direct_transfer():
        runtime.set_speed("regrasp_transfer", profile)
        target = np.array(state["relay_targets"]["direct_hover"])
        release = np.array(state["relay_targets"]["direct_release"])
        tilt = placement_targets(runtime, profile, release, np.array(state["relay_local_body"]))
        if tilt is not None:
            target = tilt["hover"]
            state["b_placement_tilt"] = {k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in tilt.items()}
        runtime.move(target, "tilted_transfer", held=True)
        if tilt is not None:
            assert_body_orientation(runtime, np.array(state["relay_local_body"]), release, tilt["world_y_deg"])
        else:
            runtime.assert_wide_end(profile, np.array(state["relay_local_body"]))

    def direct_release():
        runtime.set_speed("regrasp_release", profile, descent=True)
        tilt = state.get("b_placement_tilt")
        with runtime.contacts("held_fixture", profile):
            target = np.array(tilt["tilted_release"] if tilt is not None else state["relay_targets"]["direct_release"])
            runtime.line(target, "tilted_release", held=True)
            if tilt is not None:
                assert_body_orientation(runtime, np.array(state["relay_local_body"]),
                                        np.array(state["relay_targets"]["direct_release"]), tilt["world_y_deg"])
            else:
                runtime.assert_wide_end(profile, np.array(state["relay_local_body"]))
            runtime.gripper(True)
            runtime.detach(profile, np.array(state["relay_local_body"]), "placed")

    def direct_retreat():
        if profile["id"] == "B":
            if getattr(runtime, "supports_pick_shortcuts", False):
                if not runtime.prepare_pick_return(profile, "regrasp_final_return"):
                    raise ConfigurationError("DIRECT_RETURN_INVALID", "B direct return failed validation; no ascent commanded")
            state.setdefault("pick_shortcuts", {})["return_direct"] = True
            return dict(direct_return_planned=True, ascent_skipped=True)
        if not state.get("b_placement_tilt") and getattr(runtime, "supports_pick_shortcuts", False):
            if runtime.prepare_pick_return(profile, "regrasp_final_return"):
                return dict(direct_return_planned=True)
        runtime.set_speed("regrasp_retreat", profile)
        with runtime.contacts("placed_tool", profile):
            tilt = state.get("b_placement_tilt")
            return runtime.line(np.array(tilt["hover"] if tilt is not None else state["relay_targets"]["direct_hover"]), "tilted_retreat")

    if direct:
        for name, operation in [
            ("relay_approach", approach), ("relay_grasp", grasp), ("relay_lift", lift),
            ("tilted_transfer", direct_transfer), ("tilted_release", direct_release),
            ("tilted_retreat", direct_retreat),
            ("final_return", lambda: runtime.home(None, "regrasp_final_return")),
        ]:
            runner.step(name, operation)
        return runner.complete()

    def plan_second_grasp():
        result = verify_fresh_finish(runtime, profile, state["part"], state["fixture"],
                                     state["part"]["preferred_tool_yaw_deg"])
        state["known_regrasp_plan"] = result
        return result

    for name, operation in [
        ("relay_approach", approach), ("relay_grasp", grasp), ("relay_lift", lift),
        ("relay_transfer", transfer), ("relay_release", release), ("relay_retreat", retreat),
        ("relay_prepare_regrasp", prepare_known_regrasp),
        ("relay_prepare_scene", lambda: runtime.prepare_scene(profile, state["fixture"], np.array(state["source_body"]))),
        ("regrasp_plan", plan_second_grasp),
    ]:
        runner.step(name, operation)
    # Align vertically above the known staging grasp point, then use the established stages.
    from .workflows import finish_pick_place
    return finish_pick_place(runtime, runner, profile)
