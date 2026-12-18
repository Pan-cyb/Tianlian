"""Right loading, left noncontact simulation, right unloading. No motion by default."""

import argparse
from copy import deepcopy
from datetime import datetime
import json
import math
import os
from pathlib import Path
import time

from run_y2m_loading import LoadingRun, ROOT, read, save, checked_report
from y2m_cycle_geometry import (
    candidate_targets, tail_steps, validate_cycle_config, modeled_tool_reference_z, arm_joints,
)
from y2m_body_tolerances import nonmoving_joint_tolerance
from y2m_tail_handoffs import prepare_handoffs, execution_steps, jaw_state


DEFAULT_CYCLE = ROOT / "docs/y2m_full_cycle_trial.json"


class FullCycle:
    def __init__(self, output, loading_config, cycle_config, *, command=None):
        self.output = Path(output)
        self.loading_config = loading_config
        self.cycle_config = cycle_config
        self.driver = LoadingRun(output, loading_config, command=command)

    def prepare_homes(self, planner, state, scene):
        directory = self.output / "setup"
        directory.mkdir()
        targets = candidate_targets(self.loading_config, self.cycle_config, state, ROOT)
        steps = tail_steps(targets)[:2]
        virtual = deepcopy(state)
        for step in steps:
            virtual = planner.plan(step, virtual, scene, directory / (step["name"]+"_plan"))
        save(directory / "steps.json", steps)
        return steps, virtual

    def execute_homes(self, steps):
        setup = FullCycle(self.output / "setup", self.loading_config, self.cycle_config,
                          command=self.driver.command)
        report = dict(status="running", events=[], scope="both_arms_initial_positions")
        try:
            setup.execute_tail(steps, report)
        except (Exception, KeyboardInterrupt) as error:
            report.update(status="stopped", error=str(error))
            raise
        finally:
            save(setup.output / "workflow.json", report)

    def complete_withdrawal(self):
        runner = LoadingRun(self.output / "withdrawal", self.loading_config,
                            command=self.driver.command)
        runner.output.mkdir()
        save(runner.output / "config.json", self.loading_config)
        runner.prepare_return(from_current=True)
        runner.execute_plan("initialize", runner.output / "initialize_plan", "open")

    def prepare_tail(self, planner, state, scene, *, homes_ready=False, first_pick_reference=None):
        targets = candidate_targets(
            self.loading_config, self.cycle_config, state, ROOT,
            first_pick_tool_z_m=(first_pick_reference["tool_reference_z_m"]
                                if first_pick_reference else None))
        save(self.output / "targets.json", dict(
            frame="base_link", pose_type="wrist_not_calibrated_screwdriver_tcp",
            candidate_only=True, targets=targets,
            left_orientation="not_constrained", output_support_height_measured=False,
            output_height_reference=first_pick_reference or dict(source="configured_preview")))
        steps = tail_steps(targets, homes_ready=homes_ready)
        virtual = deepcopy(state)
        initial_states = ({"right_park": deepcopy(state), "left_home": deepcopy(state)}
                          if homes_ready else {})
        for step in steps:
            if step["kind"] != "motion":
                continue
            # Exact taught candidate endpoint on each return, not another IK branch.
            if step["name"] in ("left_return", "right_return"):
                reference = initial_states["left_home" if step["arm"] == "left" else "right_park"]
                step["goal_joint_state"] = reference["joint_state"]
            virtual = planner.plan(step, virtual, scene,
                                   self.output / (step["name"]+"_plan"))
            initial_states[step["name"]] = deepcopy(virtual)
        save(self.output / "tail_steps.json", steps)
        return steps

    def execute_tail(self, steps, report):
        self.driver.output = self.output
        for step in steps:
            name = step["name"]
            report.update(stage=name, status="running")
            save(self.output / "workflow.json", report)
            begin = time.monotonic()
            if step["kind"] == "motion":
                plan = self.output / (name+"_plan")
                self.driver.command([
                    ROOT / "ros2_ws/tools/execute_y2m_checked_hover.py", plan,
                    "--output", self.output / (name+"_execution"),
                    "--execute-authorized-hover", "--arm", step["arm"],
                    "--jaw-state", jaw_state(step),
                    "--time-scale", 1.,
                ], self.output / (name+"_execution.log"))
                result = read(self.output / (name+"_execution/execution.json"))
                if result.get("error") or result.get("outcome") not in (
                        "action_succeeded_endpoint_matched", "already_at_target_no_motion"):
                    raise RuntimeError(f"Stage did not pass: {name}: {result.get('error', result.get('outcome'))}")
                if (result.get("outcome") == "already_at_target_no_motion" and
                        (result.get("execution_requested") is not False or
                         read(plan / "report.json").get("no_motion_required") is not True)):
                    raise RuntimeError(f"No-motion stage lacks validated plan evidence: {name}")
            elif step["kind"] == "close":
                # Reuse the tested right-jaw closure contract, without changing its target.
                original = self.driver.output
                self.driver.output = self.output / name
                self.driver.output.mkdir()
                try:
                    self.driver.perform("close")
                finally:
                    self.driver.output = original
            elif step["kind"] == "release":
                original = self.driver.output
                self.driver.output = self.output / name
                self.driver.output.mkdir()
                try:
                    self.driver.perform("release")
                finally:
                    self.driver.output = original
            else:
                raise ValueError(f"Unknown full-cycle step: {step['kind']}")
            report["events"].append(dict(
                stage=name, source_stages=step.get("source_stages", [name]),
                elapsed_s=time.monotonic()-begin, started_monotonic_s=begin,
                finished_monotonic_s=time.monotonic()))
            completed = step.get("completion_stage", name)
            if completed == "left_return":
                report["left_simulation_completed"] = True
                report.setdefault("tasks_completed", {})["fastening"] = True
            if name == "output_release":
                report["unloading_released"] = True
            if completed == "right_return":
                report.setdefault("tasks_completed", {})["unloading"] = True
            save(self.output / "workflow.json", report)
        report.update(status="complete", returned_both_arms=True)


def saved_tail_start(run):
    for relative in ("initialize_plan/endpoint_state.json", "return_right_plan/endpoint_state.json"):
        file = run / relative
        if file.exists():
            return read(file)
    raise ValueError("Saved loading run has no return endpoint state")


def first_pick_height_reference(source, loading_config, *, require_measured=False):
    source = Path(source)
    visited = set()
    while source not in visited:
        visited.add(source)
        for run in (source, source / "loading"):
            endpoint = run / "pick_plan/endpoint_state.json"
            if not endpoint.exists():
                continue
            state = read(endpoint)
            kind = "planned_pick_endpoint_preview"
            execution = run / "pick_execution/execution.json"
            measured = False
            if execution.exists():
                report = read(execution)
                if report.get("outcome") == "action_succeeded_endpoint_matched":
                    sample = report.get("settled_feedback")
                    if not sample and report.get("joint_samples"):
                        sample = report["joint_samples"][-1]
                    if sample:
                        values = sample["positions"]
                        if not all(n in values and math.isfinite(values[n])
                                   for n in arm_joints("right")):
                            raise ValueError("First-pick feedback omits finite right-arm joints")
                        js = state["joint_state"]
                        js["position"] = [values.get(n, q) for n, q in zip(js["name"], js["position"])]
                        kind = "measured_pick_endpoint"
                        measured = True
            if require_measured and not measured:
                raise ValueError("Final placement height requires completed first-pick feedback")
            return dict(
                tool_reference_z_m=modeled_tool_reference_z(loading_config, state, ROOT),
                source=kind, loading_run=str(run), measured_joint_feedback=measured,
                height_type="modeled_fingertip_reference_not_contact_sensor")
        workflow = source / "workflow.json"
        parent = read(workflow).get("continuation_source") if workflow.exists() else None
        if not parent:
            break
        source = Path(parent)
    if require_measured:
        raise ValueError("No completed first-pick record for final placement height")
    return dict(tool_reference_z_m=float(loading_config["plane_z_m"]),
                source="configured_plane_preview", measured_joint_feedback=False)


def completed_loading_source(source, loading_config):
    """Accept an unexecuted tail or the captured missing-reply withdrawal case."""
    report = read(source / "workflow.json")
    if (report.get("status") != "stopped" or report.get("stage") not in (
            "plan_tail", "loading", "right_park")
            or report.get("events") or report.get("execution_requested") is not True
            or (report.get("stage") != "right_park"
                and any(source.glob("*_execution/execution.json")))):
        raise ValueError("Continuation requires a stopped tail-planning stage with no tail execution")
    loading = source / "loading"
    if read(source / "loading_config.json") != loading_config:
        raise ValueError("Loading configuration differs from the completed loading run")
    if report["stage"] == "right_park":
        result = read(source / "right_park_execution/execution.json")
        if (result.get("execution_requested") is not False
                or report.get("withdrawal_completed_after_replanning") is not True
                or set(source.glob("*_execution/execution.json")) != {
                    source / "right_park_execution/execution.json"}):
            raise ValueError("Continuation cannot repeat any requested tail action")
        _, loaded = completed_loading_source(Path(report["continuation_source"]), loading_config)
        checked_report(source / "withdrawal/initialize_execution/execution.json",
                       "outcome", "action_succeeded_endpoint_matched")
        return source / "withdrawal", loaded | {
            "status": "complete", "initialization_completed": True,
            "elapsed_s": report["loading_elapsed_s"]}
    workflow = read(loading / "workflow.json")
    checked_report(loading / "release/release.json", "release_confirmed", True)
    if report["stage"] == "plan_tail":
        if workflow.get("status") != "complete" or workflow.get("initialization_completed") is not True:
            raise ValueError("Source loading and withdrawal did not both complete")
        checked_report(loading / "initialize_execution/execution.json",
                       "outcome", "action_succeeded_endpoint_matched")
    else:
        if (workflow.get("status") != "stopped" or workflow.get("stage") != "initialize"
                or workflow.get("loading_completed") is not True
                or workflow.get("initialization_completed") is not False
                or (loading / "initialize_execution").exists()):
            raise ValueError("Withdrawal continuation requires released loading and no return execution")
        checked_report(loading / "place_execution/execution.json",
                       "outcome", "action_succeeded_endpoint_matched")
        failure = read(loading / "return_lift_plan/report.json")
        error = failure.get("error", "")
        if (failure.get("execution_requested") is not False
                or "No response after" not in error or "/compute_cartesian_path" not in error):
            raise ValueError("Withdrawal continuation only accepts a missing Cartesian planning reply")
    return loading, workflow


def check_continuation_state(current, expected):
    actual = dict(zip(current["joint_state"]["name"], current["joint_state"]["position"]))
    original = expected["joint_state"]
    for name, before in zip(original["name"], original["position"]):
        tolerance = (.02 if name.startswith(("left_", "right_"))
                     else nonmoving_joint_tolerance(name))
        if name not in actual or not abs(actual[name]-before) <= tolerance:
            raise ValueError(f"Robot state changed since completed loading: {name}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CYCLE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--execute", action="store_true",
                        help="Run loading, then the new simulated-process/unloading tail")
    parser.add_argument("--initialize-only", action="store_true",
                        help="Return both arms to configured homes only; do not operate grippers")
    parser.add_argument("--plan-tail-only", action="store_true",
                        help="Planning service requests only, using saved loading endpoint")
    parser.add_argument("--from-loading-run", type=Path)
    parser.add_argument("--continue-from", type=Path,
                        help="Continue an unexecuted tail, or released loading after return-plan reply loss")
    parser.add_argument("--namespace", default="",
                        help="Planning-only service namespace; never used for execution")
    parser.add_argument("--tail-actions", choices=("chained", "separate"), default="chained",
                        help="Join tail motion handoffs (default), or retain separate baseline actions")
    args = parser.parse_args(argv)
    if args.initialize_only and (
            args.plan_tail_only or args.continue_from or args.from_loading_run or args.namespace):
        parser.error("--initialize-only cannot be combined with planning/continuation sources")
    if args.execute and args.plan_tail_only:
        parser.error("Choose execution or tail-only planning, not both")
    if args.execute and (args.namespace or args.from_loading_run):
        parser.error("Execution always runs a fresh loading cycle on the live service")
    if args.plan_tail_only and args.from_loading_run is None:
        parser.error("Tail-only planning needs --from-loading-run")
    if args.continue_from and not args.execute:
        parser.error("--continue-from requires --execute")
    cycle = read(args.config)
    validate_cycle_config(cycle)
    loading = read(ROOT / cycle["loading_config"])
    continuation = (completed_loading_source(args.continue_from, loading)
                    if args.continue_from else None)
    withdrawal_pending = bool(continuation and
                              continuation[1].get("initialization_completed") is False)
    explicit = "business_points" in cycle
    if args.initialize_only and not explicit:
        parser.error("--initialize-only requires explicitly configured business_points")
    cycle_loading = deepcopy(loading)
    if explicit:
        cycle_loading["cycle_points"] = {
            name: deepcopy(cycle["business_points"][name])
            for name in ("fixture_place", "right_home")}
    if not args.execute and not args.plan_tail_only:
        source = args.from_loading_run or ROOT / "outputs/y2m_loading_20261210_140637"
        targets = candidate_targets(loading, cycle, saved_tail_start(source), ROOT)
        if args.initialize_only:
            print(json.dumps(dict(
                hardware_access=False, execution_requested=False, scope="initialize_both_only",
                gripper_commanded=False,
                velocity_scale=cycle["velocity_scale"],
                acceleration_scale=cycle["acceleration_scale"],
                targets={name: targets[name] for name in ("right_home", "left_home")},
                steps=tail_steps(targets)[:2]), indent=2, ensure_ascii=False))
            return
        preview_steps = tail_steps(targets, homes_ready=explicit)
        print(json.dumps(dict(hardware_access=False, execution_requested=False,
                              scope="loading_simulated_fastening_unloading",
                              first_phase="existing run_y2m_loading --mode parallel",
                              business_points=cycle.get("business_points"),
                              output_height_source=cycle.get("output_height_source", "configured"),
                              velocity_scale=cycle["velocity_scale"],
                              acceleration_scale=cycle["acceleration_scale"],
                              tasks=["right_loading_and_return", "left_simulation_and_return",
                                     "right_unloading_and_return"],
                              targets=targets,
                              setup_steps=tail_steps(targets)[:2] if explicit else [],
                              tail=preview_steps,
                              tail_actions=args.tail_actions,
                              tail_execution_steps=(execution_steps(preview_steps)
                                  if args.tail_actions == "chained" else preview_steps),
                              note="Left orientation free; all positions provisional; no tool I/O"),
                         indent=2, ensure_ascii=False))
        return
    if args.execute and (os.getenv("ROS_DOMAIN_ID"), os.getenv("ROS_LOCALHOST_ONLY")) != ("25", "0"):
        parser.error("Full-cycle execution requires live domain 25 / localhost_only=0")
    if args.plan_tail_only and (os.getenv("ROS_DOMAIN_ID"), os.getenv("ROS_LOCALHOST_ONLY")) not in (
            ("25", "0"), ("73", "1")):
        parser.error("Planning expects live25/0 or isolated73/1")
    prefix = "y2m_initialize_both_" if args.initialize_only else "y2m_full_cycle_"
    output = args.output or ROOT / "outputs" / datetime.now().strftime(prefix+"%Y%m%d_%H%M%S")
    output.mkdir(parents=True, exist_ok=False)
    save(output / "cycle_config.json", cycle)
    save(output / "loading_config.json", loading)
    save(output / "effective_loading_config.json", cycle_loading)
    save(output / "business_points.json", cycle.get("business_points", {}))
    report = dict(status="running", execution_requested=args.execute,
                  tail_actions=args.tail_actions,
                  scope=("initialize_both_only" if args.initialize_only
                         else "loading_simulated_fastening_unloading"),
                  simulated_fastening=not args.initialize_only,
                  actual_fastening=False, tool_io_commanded=False,
                  human_confirmation_required=False, automatic_retry_allowed=False,
                  left_simulation_completed=False, unloading_released=False,
                  returned_both_arms=False,
                  tasks_completed=dict(loading=False, fastening=False, unloading=False),
                  physical_grip_and_seating_independently_verified=False, events=[])
    begin = time.monotonic()
    planner = None
    workflow = FullCycle(output, cycle_loading, cycle)
    try:
        from y2m_cycle_planner import CyclePlanner
        from rosidl_runtime_py.convert import message_to_ordereddict
        if args.execute and explicit and not continuation:
            planner = CyclePlanner(ROOT / loading["model"],
                                   velocity_scale=cycle["velocity_scale"],
                                   acceleration_scale=cycle["acceleration_scale"])
            report["stage"] = "setup"
            save(output / "workflow.json", report)
            scene = planner.synchronized_scene()
            setup_steps, _ = workflow.prepare_homes(
                planner, message_to_ordereddict(scene.robot_state), scene)
            workflow.execute_homes(setup_steps)
            report["both_arms_initialized"] = True
            if args.initialize_only:
                report.update(status="complete", stage="initialize",
                              returned_both_arms=True, gripper_commanded=False)
                return
        if args.execute:
            report["stage"] = "verify_completed_loading" if continuation else "loading"
            save(output / "workflow.json", report)
            if continuation:
                loading_source, loaded = continuation
                report.update(continuation_source=str(args.continue_from.resolve()),
                              loading_reused_without_execution=True)
            else:
                loaded = LoadingRun(output / "loading", cycle_loading).run(mode="parallel")
            if not withdrawal_pending and (
                    loaded["status"] != "complete" or not loaded["initialization_completed"]):
                raise RuntimeError(f"Loading or right-arm withdrawal failed: {loaded.get('error')}")
            report["loading_elapsed_s"] = (
                loaded["loading_elapsed_s"] if withdrawal_pending else loaded["elapsed_s"])
            if withdrawal_pending:
                report["source_loading_and_wait_elapsed_s"] = loaded["elapsed_s"]
        if planner is None:
            planner = CyclePlanner(ROOT / loading["model"], namespace=args.namespace,
                                   velocity_scale=cycle["velocity_scale"],
                                   acceleration_scale=cycle["acceleration_scale"])
        scene = planner.synchronized_scene() if args.execute and explicit else planner.scene()
        if args.execute:
            state = message_to_ordereddict(scene.robot_state)
            if continuation:
                expected = (read(loading_source / "place_plan/endpoint_state.json")
                            if withdrawal_pending else saved_tail_start(loading_source))
                check_continuation_state(state, expected)
            if withdrawal_pending:
                report["stage"] = "withdrawal"
                save(output / "workflow.json", report)
                workflow.complete_withdrawal()
                report["withdrawal_completed_after_replanning"] = True
                scene = planner.synchronized_scene() if explicit else planner.scene()
                state = message_to_ordereddict(scene.robot_state)
            if explicit and continuation:
                report["stage"] = "setup"
                save(output / "workflow.json", report)
                setup_steps, _ = workflow.prepare_homes(planner, state, scene)
                workflow.execute_homes(setup_steps)
                report["both_arms_initialized"] = True
                scene = planner.synchronized_scene()
                state = message_to_ordereddict(scene.robot_state)
            report["tasks_completed"]["loading"] = True
        else:
            state = saved_tail_start(args.from_loading_run)
        save(output / "tail_initial_state.json", state)
        save(output / "tail_scene.json", message_to_ordereddict(scene))
        report["stage"] = "plan_tail"
        save(output / "workflow.json", report)
        points = deepcopy(cycle.get("business_points", {}))
        target_file = output / "loading/locate/target.json"
        if continuation:
            ancestor = args.continue_from
            visited = set()
            while ancestor not in visited:
                visited.add(ancestor)
                candidate = ancestor / "loading/locate/target.json"
                if candidate.exists():
                    target_file = candidate
                    break
                parent = read(ancestor / "workflow.json").get("continuation_source")
                if not parent:
                    break
                ancestor = Path(parent)
        if target_file.exists():
            points["first_pick"] = read(target_file)
        height_reference = None
        if cycle.get("output_height_source") == "first_pick_tool_reference":
            height_reference = first_pick_height_reference(
                output if args.execute else args.from_loading_run,
                loading, require_measured=args.execute)
            report["output_height_reference"] = height_reference
            save(output / "workflow.json", report)
        steps = workflow.prepare_tail(
            planner, state, scene, homes_ready=args.execute and explicit,
            first_pick_reference=height_reference)
        for step in steps:
            if step["name"] == "output_descend":
                points["output_place"] = step["target"]
        save(output / "business_points.json", points)
        steps = prepare_handoffs(output, steps, mode=args.tail_actions)
        report["tail_motion_actions"] = sum(s["kind"] == "motion" for s in steps)
        if args.execute:
            workflow.execute_tail(steps, report)
        else:
            report.update(status="planned", no_hardware_commands_sent=True)
    except (Exception, KeyboardInterrupt) as error:
        report.update(status="stopped", error=str(error) or "Interrupted")
    finally:
        workflow.driver.close_ros()
        if planner:
            planner.close()
        report["elapsed_s"] = time.monotonic()-begin
        save(output / "workflow.json", report)
        print(json.dumps(dict(output=str(output), **report), indent=2, ensure_ascii=False))
    if report["status"] not in ("complete", "planned"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
