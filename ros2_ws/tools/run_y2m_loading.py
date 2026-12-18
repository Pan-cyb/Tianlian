"""Single-entry automatic loading trial. Default is offline inspection only."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from y2m_trajectory_chain import chain_trajectories, endpoint_state
from y2m_background_plan import BackgroundPlacePlan


ROOT = Path(__file__).resolve().parents[2]
TOOLS = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "docs/y2m_loading_trial.json"
MOTIONS = {
    "hover": (["--target", "{target}"], 1.),
    "descend_120mm": (["--tip-z-step-m", "-0.120"], 1.),
    "fixture_above": (["--fixture-stage", "above"], 1.),
    "fixture_seat": (["--fixture-stage", "seated"], 1.),
    "initialize": (["--fixture-stage", "right"], 1.),
    "return_lift": (["--fixture-stage", "return_lift"], 1.),
    "return_right": (["--fixture-stage", "return_right"], 1.),
}
STAGES = ("locate", "plan_cycle", "pick", "close", "place", "release", "initialize")
PARALLEL_STAGES = (
    "locate", "plan_pick", "pick", "close", "wait_place", "place", "release", "initialize")
INITIALIZE_STAGES = ("initialize_open", "initialize")


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    allow_nan=False) + "\n")
    temporary.replace(path)


def resolved(config, key):
    return ROOT / config[key]


def checked_report(path, key, expected):
    report = read(path)
    if report.get("error") or report.get(key) != expected:
        raise RuntimeError(f"Stage did not pass: {path}: {report.get('error', report.get(key))}")
    return report


class LoadingRun:
    """Run once without prompts; persist results and stop on any failed stage."""

    def __init__(self, output, config, *, command=None):
        self.output = Path(output)
        self.config = config
        self.command = command or self.run_command
        self.state_path = self.output / "workflow.json"
        self.owns_ros_context = False
        self.background = None
        self.parallel = False
        self.initialize_only = False

    def run_command(self, arguments, log):
        with log.open("x") as stream:
            module_name = Path(arguments[0]).stem
            if module_name in (
                    "plan_y2m_hover_trial", "execute_y2m_checked_hover",
                    "close_y2m_trial_gripper", "release_y2m_loading_gripper"):
                # One process/ROS context for the cycle, not a cold start at each stage.
                import rclpy
                if not rclpy.ok():
                    rclpy.init()
                    self.owns_ros_context = True
                with redirect_stdout(stream), redirect_stderr(stream):
                    try:
                        importlib.import_module(module_name).main(
                            [str(value) for value in arguments[1:]])
                        returncode = 0
                    except SystemExit as error:
                        returncode = error.code or 0
            else:
                result = subprocess.run([sys.executable, "-B", *map(str, arguments)],
                                        stdout=stream, stderr=subprocess.STDOUT)
                returncode = result.returncode
        if returncode:
            lines = log.read_text(errors="replace").strip().splitlines()
            detail = lines[-1] if lines else "no error output"
            raise RuntimeError(f"{detail}; command exited {returncode}; inspect {log}")

    def plan_motion(self, stage, start_state=None, planning_scene=None):
        options, _ = MOTIONS[stage]
        plan = self.output / (stage + "_plan")
        options = [v.format(target=self.output / "locate/target.json") for v in options]
        self.command([
            TOOLS / "plan_y2m_hover_trial.py", "--model", resolved(self.config, "model"),
            "--tip-model", resolved(self.config, "tip_model"),
            "--fixture-reference", resolved(self.config, "fixture_reference"),
            "--fixture-offset-base-m", *self.config.get("fixture_offset_base_m", [0., 0., 0.]),
            "--planning-attempts", self.config.get("planning_attempts", 5),
            "--planning-time-s", self.config.get("planning_time_s", 30.),
            *(["--cycle-config", self.output / "config.json"]
              if self.config.get("cycle_points") else []),
            *(["--start-state", start_state] if start_state else []),
            *(["--planning-scene", planning_scene] if planning_scene else []),
            "--output", plan, *options,
        ], self.output / (stage + "_plan.log"))
        checked_report(plan / "report.json", "plan_code", 1)
        checked_report(plan / "report.json", "endpoint_valid", True)
        save(plan / "endpoint_state.json",
             endpoint_state(read(plan / "start_state.json"), read(plan / "trajectory.json")))
        return plan

    def execute_plan(self, stage, plan, jaw_state):
        execution = self.output / (stage + "_execution")
        self.command([
            TOOLS / "execute_y2m_checked_hover.py", plan, "--output", execution,
            "--time-scale", 1., "--execute-authorized-hover", "--jaw-state", jaw_state,
        ], self.output / (stage + "_execution.log"))
        checked_report(execution / "execution.json", "outcome",
                       "action_succeeded_endpoint_matched")

    def motion(self, stage):
        plan = self.plan_motion(stage)
        self.execute_plan(stage, plan, "open")

    def plan_cycle(self):
        self.prepare_pick()
        self.prepare_place()

    def combine(self, name, first, second):
        directory = self.output / (name + "_plan")
        directory.mkdir()
        trajectory = chain_trajectories(read(first / "trajectory.json"),
                                        read(second / "trajectory.json"))
        save(directory / "trajectory.json", trajectory)
        save(directory / "start_state.json", read(first / "start_state.json"))
        save(directory / "endpoint_state.json",
             endpoint_state(read(first / "start_state.json"), trajectory))
        save(directory / "report.json", dict(
            operation=name, plan_code=1, endpoint_valid=True,
            source_stages=[first.name, second.name], preplanned=True, added_dwell_s=0.,
            junction_velocity="zero_without_timed_dwell"))

    def prepare_pick(self):
        hover = self.plan_motion("hover")
        descent = self.plan_motion("descend_120mm", hover / "endpoint_state.json",
                                   hover / "planning_scene.json")
        self.combine("pick", hover, descent)

    def prepare_place(self):
        above = self.plan_motion("fixture_above", self.output / "pick_plan/endpoint_state.json")
        seat = self.plan_motion("fixture_seat", above / "endpoint_state.json",
                                above / "planning_scene.json")
        self.combine("place", above, seat)

    def prepare_return(self, *, from_current=False):
        start = None if from_current else self.output / "place_plan/endpoint_state.json"
        scene = None if from_current else self.output / "fixture_above_plan/planning_scene.json"
        lifted = self.plan_motion("return_lift", start, scene)
        right = self.plan_motion("return_right", lifted / "endpoint_state.json",
                                lifted / "planning_scene.json")
        self.combine("initialize", lifted, right)

    def close_ros(self):
        if self.owns_ros_context:
            import rclpy
            rclpy.shutdown()
            self.owns_ros_context = False

    def perform(self, stage):
        if stage == "locate":
            self.command([
                TOOLS / "locate_y2m_loading_target.py",
                "--config", self.output / "config.json",
                "--output", self.output / "locate", "--capture-authorized",
            ], self.output / "locate.log")
            checked_report(self.output / "locate/target.json", "target_frozen", True)
        elif stage == "initialize" and self.background:
            report = self.background.wait(stage="return")
            save(self.output / "return_ready.json", report)
            self.execute_plan(stage, self.output / "initialize_plan", "open")
        elif stage == "initialize" and not self.initialize_only:
            self.prepare_return(from_current=True)
            self.execute_plan(stage, self.output / "initialize_plan", "open")
        elif stage in MOTIONS:
            self.motion(stage)
        elif stage == "plan_cycle":
            self.plan_cycle()
        elif stage == "plan_pick":
            self.prepare_pick()
            self.background = BackgroundPlacePlan(self.output)
        elif stage == "wait_place":
            report = self.background.wait()
            save(self.output / "place_ready.json", report)
        elif stage in ("pick", "place"):
            if self.background:
                self.background.raise_if_failed()
            self.execute_plan(stage, self.output / (stage + "_plan"),
                              "open" if stage == "pick" else "holding")
        elif stage == "close":
            if self.background:
                self.background.raise_if_failed()
            self.command([
                TOOLS / "close_y2m_trial_gripper.py", "--output", self.output / "close",
                "--close-authorized", "--position-completion",
            ], self.output / "close.log")
            report = checked_report(self.output / "close/gripper_trial.json",
                                    "command_sent", True)
            values = report.get("after", {}).get("values", {})
            if values.get("error_code") != "0" or report.get("outcome") not in (
                    "object_gripped_reported_not_physically_verified",
                    "position_reached_object_presence_unverified"):
                raise RuntimeError("Closure failed; do not lift")
            from execute_y2m_checked_hover import jaw_matches
            if not jaw_matches(values, "holding"):
                raise RuntimeError("Closure feedback outside tested states; do not lift")
        elif stage in ("release", "initialize_open"):
            self.command([
                TOOLS / "release_y2m_loading_gripper.py",
                "--output", self.output / stage, "--release-authorized",
            ], self.output / (stage + ".log"))
            checked_report(self.output / stage / "release.json", "release_confirmed", True)

    def run(self, *, initialize_only=False, mode="serial"):
        self.output.mkdir(parents=True, exist_ok=False)
        save(self.output / "config.json", self.config)
        self.parallel = mode == "parallel" and not initialize_only
        self.initialize_only = initialize_only
        stages = INITIALIZE_STAGES if initialize_only else (
            PARALLEL_STAGES if self.parallel else STAGES)
        state = dict(status="running", next=0, events=[],
                     mode="initialize" if initialize_only else mode,
                     started_monotonic_s=time.monotonic(),
                     scope="initialize_only" if initialize_only else "automatic_loading_and_initialize",
                     loading_completed=False, initialization_completed=False,
                     arm_retreat_performed=False,
                     human_confirmation_required=False,
                     grip_verification="jaw_position_not_object_presence",
                     seating_verification="taught_pose_endpoint_not_contact_sensor")
        try:
            for index in range(state["next"], len(stages)):
                stage = stages[index]
                state.update(next=index, stage=stage, status="running")
                save(self.state_path, state)
                print(f"[{index + 1}/{len(stages)}] {stage}", flush=True)
                started = time.monotonic()
                self.perform(stage)
                finished = time.monotonic()
                state["events"].append(dict(stage=stage, evidence="stage_report",
                                            elapsed_s=finished-started,
                                            started_monotonic_s=started,
                                            finished_monotonic_s=finished,
                                            completed_at=datetime.now().astimezone().isoformat()))
                if stage == "release":
                    state.update(loading_completed=True,
                                 loading_elapsed_s=finished-state["started_monotonic_s"])
                elif stage == "initialize":
                    state.update(initialization_completed=True,
                                 arm_retreat_performed=not initialize_only)
                state["next"] = index + 1
                save(self.state_path, state)
                print(f"  completed: {stage}", flush=True)
            state.update(status="complete")
        except (Exception, KeyboardInterrupt) as error:
            state.update(status="stopped", error=str(error) or "Interrupted",
                         automatic_retry_allowed=False)
        finally:
            if self.background:
                self.background.close()
            self.close_ros()
            state["finished_monotonic_s"] = time.monotonic()
            state["elapsed_s"] = state["finished_monotonic_s"]-state["started_monotonic_s"]
        save(self.state_path, state)
        return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--mode", choices=("serial", "parallel"), default="serial",
                        help="serial preplans loading; parallel overlaps place planning; both return after release")
    parser.add_argument("--initialize-only", action="store_true",
                        help="Open right jaw, then move right arm 100 mm right of fixture")
    args = parser.parse_args()
    config = read(args.config)
    required = ("model", "tip_model", "fixture_reference")
    if not args.initialize_only:
        required += ("camera_candidate", "vision_reference", "reference_target", "weights",
                     "yolo_python")
    for key in required:
        if not resolved(config, key).is_file():
            parser.error(f"Missing {key}: {resolved(config, key)}")
    if not args.execute:
        reference = read(resolved(config, "fixture_reference"))["base_link_corroboration"]
        from plan_y2m_hover_trial import fixture_stage_position
        position = fixture_stage_position(reference["position_m"], "right", .100,
                                          config.get("fixture_offset_base_m", [0., 0., 0.]))
        if not args.initialize_only:
            position[2] += .080
        print(json.dumps(dict(mode="offline_dry_run", hardware_access=False,
                              execution_mode=args.mode,
                              stages=INITIALIZE_STAGES if args.initialize_only else (
                                  PARALLEL_STAGES if args.mode == "parallel" else STAGES),
                              motions={k: MOTIONS[k] for k in
                                       (("initialize",) if args.initialize_only else
                                        ("hover", "descend_120mm", "fixture_above", "fixture_seat",
                                         "return_lift", "return_right"))
                                       if k in MOTIONS},
                              initialization_target=dict(
                                  frame="base_link", direction="robot_right_negative_Y",
                                  wrist_position_m=position.tolist(),
                                  quaternion_xyzw=reference["orientation_xyzw"],
                                  height=("same_as_seated_fixture_reference" if args.initialize_only
                                          else "80mm_above_release_height_no_final_descent")),
                              initialization_opens_gripper=args.initialize_only,
                              returns_to_initialization_after_release=not args.initialize_only,
                              return_rise_m=0. if args.initialize_only else .080,
                              config=config),
                         ensure_ascii=False, indent=2))
        return
    if (os.getenv("ROS_DOMAIN_ID"), os.getenv("ROS_LOCALHOST_ONLY")) != ("25", "0"):
        parser.error("Execution requires live domain 25 / localhost_only=0")
    output = args.output or ROOT / "outputs" / datetime.now().strftime(
        "y2m_initialize_%Y%m%d_%H%M%S" if args.initialize_only
        else "y2m_loading_%Y%m%d_%H%M%S")
    result = LoadingRun(output, config).run(initialize_only=args.initialize_only, mode=args.mode)
    print(json.dumps(dict(output=str(output), **result), ensure_ascii=False, indent=2))
    if result["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
