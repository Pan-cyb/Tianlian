"""Full-cycle geometry, ordering, fail-stop and both-arm helpers without hardware."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ros2_ws/tools"))
from run_y2m_loading import read, save
from run_y2m_full_cycle import (
    FullCycle, saved_tail_start, main, completed_loading_source, check_continuation_state,
)
from y2m_cycle_geometry import (
    candidate_targets, tail_steps, mirror_pose, pose_matrix, arm_joints,
)
from execute_y2m_checked_hover import slow_trajectory, trajectory_arm, validate_no_motion_path
from y2m_trajectory_chain import endpoint_state, chain_trajectories
from y2m_cycle_planner import solve_pose, normalize_plan_trajectory


def trajectory(arm, value=0., end=.01):
    return dict(joint_trajectory=dict(joint_names=arm_joints(arm), points=[
        dict(positions=[q]*7, velocities=[0.]*7, accelerations=[0.]*7,
             time_from_start=dict(sec=i, nanosec=0)) for i, q in enumerate((value, end))]))


class FullCycleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name)
        self.loading = read(ROOT / "docs/y2m_loading_trial.json")
        self.explicit_cycle = read(ROOT / "docs/y2m_full_cycle_trial.json")
        self.cycle = read(ROOT / "outputs/y2m_full_cycle_20261211_183534/cycle_config.json")
        self.legacy_config = self.output / "legacy_cycle.json"
        save(self.legacy_config, self.cycle)
        self.state = saved_tail_start(ROOT / "outputs/y2m_loading_20261210_140637")

    def test_candidate_geometry_mirrors_home_and_offsets_output(self):
        config = self.cycle | {"home_right_shift_m": 0., "unload_forward_m": 0.,
                               "left_home_extra_right_m": 0.}
        targets = candidate_targets(self.loading, config, self.state, ROOT)
        right, left = map(pose_matrix, (targets["right_home"], targets["left_home"]))
        np.testing.assert_allclose(left, mirror_pose(right), atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(left[:3, :3]), 1.)
        seat, output = map(pose_matrix, (targets["right_fixture"], targets["right_output"]))
        np.testing.assert_allclose(output[:3, 3]-seat[:3, 3], [0., -.05, 0.])
        above, low = map(pose_matrix, (targets["left_fixture_above"], targets["left_sim_low"]))
        np.testing.assert_allclose(above[:3, 3]-low[:3, 3], [0., 0., .04])
        self.assertGreater(low[2, 3], seat[2, 3]+.05)

    def test_output_forward_offset_only_moves_output_and_approach(self):
        original = candidate_targets(
            self.loading, self.cycle | {"output_forward_m": 0.}, self.state, ROOT)
        shifted = candidate_targets(
            self.loading, self.cycle | {"output_forward_m": .02}, self.state, ROOT)
        for name in original:
            before, after = map(pose_matrix, (original[name], shifted[name]))
            expected = before.copy()
            if name in ("right_output", "right_output_above"):
                expected[0, 3] += .02
            np.testing.assert_allclose(after, expected, atol=1e-12)
        steps = {step["name"]: step for step in tail_steps(shifted)}
        for name in ("output_above", "output_rise"):
            self.assertEqual(steps[name]["target"], shifted["right_output_above"])
        self.assertEqual(steps["output_descend"]["target"], shifted["right_output"])

    def test_missing_output_forward_offset_preserves_old_geometry(self):
        config = deepcopy(self.cycle)
        config.pop("output_forward_m")
        actual = candidate_targets(self.loading, config, self.state, ROOT)
        expected = candidate_targets(
            self.loading, self.cycle | {"output_forward_m": 0.}, self.state, ROOT)
        self.assertEqual(actual, expected)

    def test_unload_forward_only_moves_final_pick_and_approach(self):
        original = candidate_targets(
            self.loading, self.cycle | {"unload_forward_m": 0.}, self.state, ROOT)
        actual = candidate_targets(self.loading, self.cycle, self.state, ROOT)
        for name in original:
            expected = pose_matrix(original[name])
            if name in ("right_fixture", "right_fixture_above"):
                expected[0, 3] += .02
            np.testing.assert_allclose(pose_matrix(actual[name]), expected, atol=1e-12)
        steps = {step["name"]: step for step in tail_steps(actual)}
        for name in ("unload_above", "unload_lift"):
            self.assertEqual(steps[name]["target"], actual["right_fixture_above"])
        self.assertEqual(steps["unload_descend"]["target"], actual["right_fixture"])

    def test_both_homes_shift_together_right_not_mirrored(self):
        original = candidate_targets(
            self.loading, self.cycle | {"home_right_shift_m": 0.}, self.state, ROOT)
        actual = candidate_targets(self.loading, self.cycle, self.state, ROOT)
        for name in original:
            expected = pose_matrix(original[name])
            if name in ("right_home", "left_home"):
                expected[1, 3] -= .1
            np.testing.assert_allclose(pose_matrix(actual[name]), expected, atol=1e-12)
        steps = {step["name"]: step for step in tail_steps(actual)}
        self.assertEqual(steps["right_return"]["target"], actual["right_home"])
        self.assertEqual(steps["left_return"]["target"], actual["left_home"])

    def test_missing_unload_and_home_offsets_preserves_old_targets(self):
        config = deepcopy(self.cycle)
        config.pop("unload_forward_m")
        config.pop("home_right_shift_m")
        config.pop("left_home_extra_right_m")
        actual = candidate_targets(self.loading, config, self.state, ROOT)
        expected = candidate_targets(
            self.loading, self.cycle | {"unload_forward_m": 0., "home_right_shift_m": 0.,
                                       "left_home_extra_right_m": 0.},
            self.state, ROOT)
        self.assertEqual(actual, expected)

    def test_left_home_extra_shift_only_moves_left_initial_and_return(self):
        original = candidate_targets(
            self.loading, self.cycle | {"left_home_extra_right_m": 0.}, self.state, ROOT)
        actual = candidate_targets(self.loading, self.cycle, self.state, ROOT)
        for name in original:
            expected = pose_matrix(original[name])
            if name == "left_home":
                expected[1, 3] -= .05
            np.testing.assert_allclose(pose_matrix(actual[name]), expected, atol=1e-12)
        steps = {step["name"]: step for step in tail_steps(actual)}
        self.assertEqual(steps["left_home"]["target"], actual["left_home"])
        self.assertEqual(steps["left_return"]["target"], actual["left_home"])

    def test_left_home_moves_back_left_100mm_without_changing_pick_place(self):
        previous = candidate_targets(
            self.loading, self.cycle | {"left_home_extra_right_m": .15}, self.state, ROOT)
        actual = candidate_targets(self.loading, self.cycle, self.state, ROOT)
        for name in previous:
            expected = pose_matrix(previous[name])
            if name == "left_home":
                expected[1, 3] += .10
            np.testing.assert_allclose(pose_matrix(actual[name]), expected, atol=1e-12)

    def test_invalid_offsets_and_unknown_override_rejected(self):
        for changed in ({"left_sim_descent_m": .2}, {"output_right_m": float("nan")},
                        {"output_forward_m": float("nan")},
                        {"output_forward_m": float("inf")},
                        {"unload_forward_m": float("nan")},
                        {"unload_forward_m": float("inf")},
                        {"home_right_shift_m": float("nan")},
                        {"home_right_shift_m": float("inf")},
                        {"left_home_extra_right_m": float("nan")},
                        {"left_home_extra_right_m": float("inf")},
                        {"pose_overrides": {"unknown": {}}}):
            with self.assertRaises(ValueError):
                candidate_targets(self.loading, self.cycle | changed, self.state, ROOT)

    def test_all_left_motion_is_finished_before_right_unloading(self):
        targets = candidate_targets(self.loading, self.cycle, self.state, ROOT)
        steps = tail_steps(targets)
        names = [s["name"] for s in steps]
        self.assertLess(names.index("left_return"), names.index("unload_above"))
        self.assertLess(names.index("unload_close"), names.index("unload_lift"))
        self.assertLess(names.index("output_descend"), names.index("output_release"))
        self.assertEqual(names[-1], "right_return")
        left = [s for s in steps if s.get("arm") == "left"]
        self.assertTrue(all(s["orientation_free"] for s in left))

    def test_prepare_tail_carries_virtual_other_arm_and_exact_home_state(self):
        class Planner:
            def __init__(self):
                self.seen = []
            def plan(self, step, state, scene, output):
                self.seen.append((deepcopy(step), deepcopy(state)))
                output.mkdir()
                result = deepcopy(state)
                js = result["joint_state"]
                selected = arm_joints(step["arm"])
                for i, name in enumerate(js["name"]):
                    if name in selected:
                        js["position"][i] += .001
                return result
        planner = Planner()
        run = FullCycle(self.output, self.loading, self.cycle)
        steps = run.prepare_tail(planner, self.state, object())
        self.assertEqual(len(planner.seen), sum(s["kind"] == "motion" for s in steps))
        home = next(state for step, state in planner.seen if step["name"] == "left_above")
        returned = next(step for step, _ in planner.seen if step["name"] == "left_return")
        self.assertEqual(returned["goal_joint_state"], home["joint_state"])
        after_left = next(state for step, state in planner.seen if step["name"] == "unload_above")
        left_slots = [after_left["joint_state"]["name"].index(n) for n in arm_joints("left")]
        self.assertTrue(any(after_left["joint_state"]["position"][i] !=
                            self.state["joint_state"]["position"][i] for i in left_slots))

    def test_planning_failure_never_calls_execution(self):
        def fail(*args):
            raise RuntimeError("Unreachable left candidate")
        commands = []
        run = FullCycle(self.output, self.loading, self.cycle,
                        command=lambda *args: commands.append(args))
        with self.assertRaisesRegex(RuntimeError, "Unreachable"):
            run.prepare_tail(SimpleNamespace(plan=fail), self.state, object())
        self.assertFalse(commands)

    def test_failed_left_return_prevents_unload_close_and_release(self):
        commands = []
        def command(argv, log):
            commands.append(list(map(str, argv)))
            output = Path(argv[argv.index("--output")+1])
            output.mkdir()
            save(output / "execution.json", dict(outcome="stopped_or_blocked"))
        run = FullCycle(self.output, self.loading, self.cycle, command=command)
        target = candidate_targets(self.loading, self.cycle, self.state, ROOT)
        step = next(s for s in tail_steps(target) if s["name"] == "left_return")
        report = dict(events=[], status="running")
        with self.assertRaisesRegex(RuntimeError, "did not pass"):
            run.execute_tail([step, dict(name="unload_close", kind="close")], report)
        self.assertEqual(len(commands), 1)
        self.assertIn("left", commands[0])
        self.assertNotIn("close_y2m_trial_gripper.py", " ".join(commands[0]))

    def test_loading_failure_never_starts_tail_planning_or_left_motion(self):
        output = self.output / "failed_loading"
        planner = Mock()
        with patch.dict("os.environ", {"ROS_DOMAIN_ID": "25", "ROS_LOCALHOST_ONLY": "0"}), \
                patch("run_y2m_full_cycle.LoadingRun.run",
                      return_value=dict(status="stopped", error="release not confirmed")), \
                patch.dict(sys.modules, {"y2m_cycle_planner": SimpleNamespace(CyclePlanner=planner)}):
            with self.assertRaises(SystemExit):
                main(["--execute", "--config", str(self.legacy_config), "--output", str(output)])
        planner.assert_not_called()
        report = read(output / "workflow.json")
        self.assertEqual(report["stage"], "loading")
        self.assertEqual(report["status"], "stopped")
        self.assertFalse(report["left_simulation_completed"])

    def test_invalid_new_config_is_rejected_before_any_loading(self):
        file = self.output / "bad_config.json"
        save(file, self.cycle | {"velocity_scale": 0.})
        with patch("run_y2m_full_cycle.LoadingRun.run") as loading:
            with self.assertRaisesRegex(ValueError, "scales"):
                main(["--execute", "--config", str(file)])
        loading.assert_not_called()

    def test_successful_tail_uses_right_jaw_only_and_expected_arm_order(self):
        commands = []
        def command(argv, log):
            argv = list(map(str, argv))
            commands.append(argv)
            output = Path(argv[argv.index("--output")+1])
            output.mkdir()
            if "execute_y2m_checked_hover" in argv[0]:
                save(output / "execution.json", dict(outcome="action_succeeded_endpoint_matched"))
            elif "close_y2m_trial_gripper" in argv[0]:
                save(output / "gripper_trial.json", dict(
                    command_sent=True, outcome="position_reached_object_presence_unverified",
                    after=dict(values=dict(openlen="400", status="4", error_code="0"))))
            else:
                save(output / "release.json", dict(release_confirmed=True))
        run = FullCycle(self.output, self.loading, self.cycle, command=command)
        targets = candidate_targets(self.loading, self.cycle, self.state, ROOT)
        report = dict(status="running", events=[])
        run.execute_tail(tail_steps(targets), report)
        self.assertEqual(report["status"], "complete")
        self.assertTrue(report["left_simulation_completed"])
        self.assertTrue(report["unloading_released"])
        self.assertTrue(report["returned_both_arms"])
        close_index = next(i for i, c in enumerate(commands) if "close_y2m" in c[0])
        left_indices = [i for i, c in enumerate(commands)
                        if "--arm" in c and c[c.index("--arm")+1] == "left"]
        self.assertLess(max(left_indices), close_index)
        self.assertFalse(any("relay" in str(c) or "screwdriver" in str(c) for c in commands))

    def test_left_trajectory_default_right_still_rejects_wrong_or_mixed_arm(self):
        left = trajectory("left")
        self.assertEqual(trajectory_arm(left), "left")
        with self.assertRaises(ValueError):
            slow_trajectory(left, 1.)
        self.assertEqual(slow_trajectory(left, 1., arm="left"), left)
        with self.assertRaisesRegex(ValueError, "different arms"):
            chain_trajectories(left, trajectory("right"))
        bad = trajectory("left")
        bad["joint_trajectory"]["joint_names"][-1] = arm_joints("right")[-1]
        with self.assertRaises(ValueError):
            endpoint_state(self.state, bad)

    def test_left_endpoint_preserves_right_arm_and_body(self):
        updated = endpoint_state(self.state, trajectory("left"))
        for n, before, after in zip(self.state["joint_state"]["name"],
                                     self.state["joint_state"]["position"],
                                     updated["joint_state"]["position"]):
            self.assertEqual(after, .01 if n.startswith("left_") else before)

    def test_stationary_single_point_gets_validation_only_representation(self):
        raw = trajectory("right", 0., 0.)
        raw["joint_trajectory"]["points"] = raw["joint_trajectory"]["points"][:1]
        start = dict(joint_state=dict(name=arm_joints("right"), position=[0.]*7))
        result, stationary = normalize_plan_trajectory(raw, start, "right", 1.)
        self.assertTrue(stationary)
        self.assertEqual(len(raw["joint_trajectory"]["points"]), 1)
        self.assertEqual(len(result["joint_trajectory"]["points"]), 2)
        validate_no_motion_path(result)
        self.assertEqual(endpoint_state(start, result)["joint_state"]["position"], [0.]*7)

    def test_single_point_cannot_hide_a_motion_or_nonstationary_result(self):
        start = dict(joint_state=dict(name=arm_joints("right"), position=[0.]*7))
        for changed in ("position", "velocity", "arm", "time"):
            raw = trajectory("right", 0., 0.)
            raw["joint_trajectory"]["points"] = raw["joint_trajectory"]["points"][:1]
            p = raw["joint_trajectory"]["points"][0]
            if changed == "position":
                p["positions"][0] = .01
            elif changed == "velocity":
                p["velocities"][0] = .01
            elif changed == "arm":
                raw["joint_trajectory"]["joint_names"] = arm_joints("left")
            else:
                p["time_from_start"]["sec"] = 1
            with self.assertRaises(ValueError):
                normalize_plan_trajectory(raw, start, "right", 1.)

    def test_saved_already_parked_failure_is_a_valid_stationary_result(self):
        directory = ROOT / "outputs/y2m_full_cycle_20261211_170200/right_park_plan"
        if not directory.exists():
            self.skipTest("Captured single-point result unavailable")
        raw = read(directory / "raw_trajectory.json")
        start = read(directory / "start_state.json")
        result, stationary = normalize_plan_trajectory(raw, start, "right", 1.)
        self.assertTrue(stationary)
        validate_no_motion_path(result)

    def test_no_motion_metadata_never_admits_a_changing_path(self):
        for field in ("positions", "velocities", "accelerations"):
            bad = trajectory("left", 0., 0.)
            bad["joint_trajectory"]["points"][-1][field][0] = .01
            with self.assertRaisesRegex(ValueError, "No-motion"):
                validate_no_motion_path(bad)

    def test_validated_no_motion_step_advances_without_faking_action_success(self):
        plan = self.output / "right_park_plan"
        plan.mkdir()
        save(plan / "report.json", dict(no_motion_required=True))
        calls = []
        def command(argv, log):
            calls.append(argv)
            output = Path(argv[argv.index("--output")+1])
            output.mkdir()
            save(output / "execution.json", dict(
                outcome="already_at_target_no_motion", execution_requested=False))
        run = FullCycle(self.output, self.loading, self.cycle, command=command)
        target = candidate_targets(self.loading, self.cycle, self.state, ROOT)
        run.execute_tail(tail_steps(target)[:1], dict(events=[]))
        self.assertEqual(len(calls), 1)
        result = read(self.output / "right_park_execution/execution.json")
        self.assertFalse(result["execution_requested"])
        self.assertEqual(result["outcome"], "already_at_target_no_motion")

    def test_continuation_accepts_only_planning_failure_after_verified_loading(self):
        source = self.output / "source"
        source.mkdir()
        save(source / "workflow.json", dict(
            status="stopped", stage="plan_tail", events=[], execution_requested=True))
        save(source / "loading_config.json", self.loading)
        loading = source / "loading"
        (loading / "release").mkdir(parents=True)
        (loading / "initialize_execution").mkdir()
        save(loading / "workflow.json", dict(status="complete", initialization_completed=True))
        save(loading / "release/release.json", dict(release_confirmed=True))
        save(loading / "initialize_execution/execution.json", dict(
            outcome="action_succeeded_endpoint_matched"))
        self.assertEqual(completed_loading_source(source, self.loading)[0], loading)
        save(source / "workflow.json", dict(
            status="stopped", stage="left_return", events=[], execution_requested=True))
        with self.assertRaisesRegex(ValueError, "no tail execution"):
            completed_loading_source(source, self.loading)
        save(source / "workflow.json", dict(
            status="stopped", stage="plan_tail", events=[], execution_requested=True))
        (source / "left_home_execution").mkdir()
        save(source / "left_home_execution/execution.json", dict(execution_requested=True))
        with self.assertRaisesRegex(ValueError, "no tail execution"):
            completed_loading_source(source, self.loading)

    def test_continuation_rejects_changed_or_nonfinite_robot_state(self):
        check_continuation_state(self.state, self.state)
        for value in (.1, float("nan")):
            changed = deepcopy(self.state)
            changed["joint_state"]["position"][0] += value
            with self.assertRaisesRegex(ValueError, "state changed"):
                check_continuation_state(changed, self.state)

    def make_withdrawal_source(self):
        source = self.output / "withdrawal_source"
        source.mkdir()
        save(source / "workflow.json", dict(
            status="stopped", stage="loading", events=[], execution_requested=True))
        save(source / "loading_config.json", self.loading)
        loading = source / "loading"
        (loading / "release").mkdir(parents=True)
        (loading / "place_execution").mkdir()
        (loading / "return_lift_plan").mkdir()
        save(loading / "workflow.json", dict(
            status="stopped", stage="initialize", loading_completed=True,
            initialization_completed=False, elapsed_s=47., loading_elapsed_s=22.))
        save(loading / "release/release.json", dict(release_confirmed=True))
        save(loading / "place_execution/execution.json", dict(
            outcome="action_succeeded_endpoint_matched"))
        save(loading / "return_lift_plan/report.json", dict(
            execution_requested=False,
            error="No response after 30.0s: /compute_cartesian_path; do not execute"))
        return source

    def test_continuation_accepts_released_loading_with_unexecuted_return_timeout(self):
        source = self.make_withdrawal_source()
        loading, report = completed_loading_source(source, self.loading)
        self.assertEqual(loading, source / "loading")
        self.assertTrue(report["loading_completed"])
        self.assertFalse(report["initialization_completed"])

    def test_withdrawal_continuation_rejects_possible_action_or_other_plan_failures(self):
        source = self.make_withdrawal_source()
        loading = source / "loading"
        directory = loading / "initialize_execution"
        directory.mkdir()
        with self.assertRaisesRegex(ValueError, "no return execution"):
            completed_loading_source(source, self.loading)
        directory.rmdir()
        for error in ("Incomplete leveling path", "No response after 30s: /other_service"):
            save(loading / "return_lift_plan/report.json", dict(
                execution_requested=False, error=error))
            with self.assertRaisesRegex(ValueError, "missing Cartesian"):
                completed_loading_source(source, self.loading)

    def test_withdrawal_continuation_requires_successful_place_and_release(self):
        source = self.make_withdrawal_source()
        file = source / "loading/release/release.json"
        save(file, dict(release_confirmed=False))
        with self.assertRaisesRegex(RuntimeError, "did not pass"):
            completed_loading_source(source, self.loading)
        save(file, dict(release_confirmed=True))
        save(source / "loading/place_execution/execution.json", dict(outcome="stopped"))
        with self.assertRaisesRegex(RuntimeError, "did not pass"):
            completed_loading_source(source, self.loading)

    def test_withdrawal_replans_from_current_then_executes_only_return_with_open_jaw(self):
        run = FullCycle(self.output, self.loading, self.cycle)
        with patch("run_y2m_full_cycle.LoadingRun.prepare_return") as plan, \
                patch("run_y2m_full_cycle.LoadingRun.execute_plan") as execute:
            run.complete_withdrawal()
        plan.assert_called_once_with(from_current=True)
        execute.assert_called_once_with(
            "initialize", self.output / "withdrawal/initialize_plan", "open")
        self.assertFalse((self.output / "loading").exists())

    def test_failed_withdrawal_plan_never_sends_its_action(self):
        run = FullCycle(self.output, self.loading, self.cycle)
        with patch("run_y2m_full_cycle.LoadingRun.prepare_return",
                   side_effect=RuntimeError("still no response")), \
                patch("run_y2m_full_cycle.LoadingRun.execute_plan") as execute:
            with self.assertRaisesRegex(RuntimeError, "still no response"):
                run.complete_withdrawal()
        execute.assert_not_called()

    def test_withdrawal_continuation_skips_loading_and_checks_state_before_retreat(self):
        source = self.make_withdrawal_source()
        (source / "loading/place_plan").mkdir()
        save(source / "loading/place_plan/endpoint_state.json", self.state)
        output = self.output / "continued"
        planner = Mock()
        phases = []
        with patch.dict("os.environ", {"ROS_DOMAIN_ID": "25", "ROS_LOCALHOST_ONLY": "0"}), \
                patch("run_y2m_full_cycle.LoadingRun.run") as loading, \
                patch("run_y2m_full_cycle.check_continuation_state",
                      side_effect=lambda *args: phases.append("check")), \
                patch("run_y2m_full_cycle.FullCycle.complete_withdrawal",
                      side_effect=lambda: phases.append("withdrawal")), \
                patch("run_y2m_full_cycle.FullCycle.prepare_tail", return_value=[]), \
                patch("run_y2m_full_cycle.FullCycle.execute_tail",
                      side_effect=lambda steps, report: report.update(status="complete")), \
                patch("rosidl_runtime_py.convert.message_to_ordereddict", return_value=self.state), \
                patch.dict(sys.modules, {
                    "y2m_cycle_planner": SimpleNamespace(CyclePlanner=Mock(return_value=planner))}):
            main(["--execute", "--config", str(self.legacy_config),
                  "--continue-from", str(source), "--output", str(output)])
        loading.assert_not_called()
        self.assertEqual(phases, ["check", "withdrawal"])
        self.assertEqual(planner.scene.call_count, 2)
        report = read(output / "workflow.json")
        self.assertTrue(report["loading_reused_without_execution"])
        self.assertTrue(report["withdrawal_completed_after_replanning"])
        self.assertEqual(report["loading_elapsed_s"], 22.)
        self.assertEqual(report["source_loading_and_wait_elapsed_s"], 47.)

    def test_captured_return_timeout_requires_withdrawal_not_new_loading(self):
        source = ROOT / "outputs/y2m_full_cycle_20261211_183534"
        if not source.exists():
            self.skipTest("Captured return timeout unavailable")
        loading, report = completed_loading_source(source, self.loading)
        self.assertEqual(loading, source / "loading")
        self.assertTrue(report["loading_completed"])
        self.assertFalse(report["initialization_completed"])

    def test_failed_continuation_state_or_withdrawal_never_starts_tail_or_loading(self):
        source = self.make_withdrawal_source()
        (source / "loading/place_plan").mkdir()
        save(source / "loading/place_plan/endpoint_state.json", self.state)
        for failure in ("state", "withdrawal"):
            with self.subTest(failure=failure):
                output = self.output / ("failed_" + failure)
                planner = Mock()
                with patch.dict("os.environ", {"ROS_DOMAIN_ID": "25", "ROS_LOCALHOST_ONLY": "0"}), \
                        patch("run_y2m_full_cycle.LoadingRun.run") as loading, \
                        patch("run_y2m_full_cycle.check_continuation_state",
                              side_effect=ValueError("state changed") if failure == "state" else None), \
                        patch("run_y2m_full_cycle.FullCycle.complete_withdrawal",
                              side_effect=RuntimeError("withdrawal failed")) as withdrawal, \
                        patch("run_y2m_full_cycle.FullCycle.prepare_tail") as tail, \
                        patch("rosidl_runtime_py.convert.message_to_ordereddict",
                              return_value=self.state), \
                        patch.dict(sys.modules, {"y2m_cycle_planner": SimpleNamespace(
                            CyclePlanner=Mock(return_value=planner))}):
                    with self.assertRaises(SystemExit):
                        main(["--execute", "--config", str(self.legacy_config),
                              "--continue-from", str(source), "--output", str(output)])
                loading.assert_not_called()
                tail.assert_not_called()
                if failure == "state":
                    withdrawal.assert_not_called()
                self.assertEqual(read(output / "workflow.json")["status"], "stopped")

    def test_captured_planning_failure_is_continuable_without_loading_again(self):
        source = ROOT / "outputs/y2m_full_cycle_20261211_170200"
        if not source.exists():
            self.skipTest("Captured completed loading source unavailable")
        loading, report = completed_loading_source(source, self.loading)
        self.assertEqual(loading, source / "loading")
        self.assertEqual(report["status"], "complete")

    def test_free_orientation_solver_ignores_unreachable_orientation(self):
        names = arm_joints("left")
        state = dict(joint_state=dict(name=names, position=[0.]*7))
        def fk(sample):
            result = np.eye(4)
            result[:3, 3] = sample["joint_state"]["position"][:3]
            return result
        goal = np.eye(4)
        goal[:3, 3] = [.2, .3, .4]
        goal[:3, :3] = np.diag([-1., -1., 1.])
        q = solve_pose(fk, state, "left", goal, (-np.ones(7), np.ones(7)),
                       orientation_free=True)
        np.testing.assert_allclose(q[:3], goal[:3, 3], atol=.001)
        with self.assertRaisesRegex(RuntimeError, "No checked"):
            solve_pose(fk, state, "left", goal, (-np.ones(7), np.ones(7)))


if __name__ == "__main__":
    unittest.main()
