"""Offline workflow tests: no camera, ROS node, planner, or controller is used."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ros2_ws/tools"))
from locate_y2m_loading_target import frozen_target
from run_y2m_loading import DEFAULT_CONFIG, LoadingRun, MOTIONS, STAGES, read, save
from execute_y2m_checked_hover import jaw_matches
from close_y2m_trial_gripper import closure_kind
from plan_y2m_hover_trial import (
    model_joint_bounds, fixture_stage_position, horizontal_wrist_rotation,
)


class LoadingTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.output = Path(self.directory.name) / "run"
        self.config = read(DEFAULT_CONFIG)
        self.commands = []
        self.fail_stage = None
        self.close_outcome = "position_reached_object_presence_unverified"
        self.close_fault = "0"
        self.release_confirmed = True
        self.plan_failure = None

    def command(self, argv, log):
        argv = list(map(str, argv))
        self.commands.append(argv)
        name = Path(argv[0]).name
        output = Path(argv[argv.index("--output")+1])
        output.mkdir()
        if name == "locate_y2m_loading_target.py":
            save(output / "target.json", dict(target_frozen=True))
        elif name == "plan_y2m_hover_trial.py":
            save(output / "report.json", dict(
                plan_code=-1 if output.name == self.plan_failure else 1, endpoint_valid=True))
            names = [f"right_tl_robot_joint{i}" for i in range(1, 8)]
            start = (read(argv[argv.index("--start-state")+1]) if "--start-state" in argv else
                     dict(joint_state=dict(name=names, position=[0.]*7)))
            q = dict(zip(start["joint_state"]["name"], start["joint_state"]["position"]))
            points = [dict(positions=[q[name]+i*.01 for name in names],
                           velocities=[0.]*7, accelerations=[0.]*7,
                           time_from_start=dict(sec=i, nanosec=0)) for i in (0, 1)]
            save(output / "start_state.json", start)
            save(output / "planning_scene.json", dict(robot_state=start))
            save(output / "trajectory.json",
                 dict(joint_trajectory=dict(joint_names=names, points=points)))
        elif name == "execute_y2m_checked_hover.py":
            save(output / "execution.json", dict(outcome=(
                "stopped_or_blocked" if self.fail_stage == output.name
                else "action_succeeded_endpoint_matched")))
        elif name == "close_y2m_trial_gripper.py":
            save(output / "gripper_trial.json", dict(
                command_sent=True, outcome=self.close_outcome,
                after=dict(values=dict(error_code=self.close_fault, status="4", openlen="400"))))
        elif name == "release_y2m_loading_gripper.py":
            save(output / "release.json", dict(release_confirmed=self.release_confirmed))
        else:
            self.fail(f"Unexpected child: {name}")

    def run_workflow(self):
        return LoadingRun(self.output, self.config, command=self.command).run()

    def test_all_stages_once_in_order(self):
        with patch("builtins.input", side_effect=AssertionError("No prompts allowed")), \
                patch("sys.stdin", None):
            state = self.run_workflow()
        self.assertEqual(state["status"], "complete")
        self.assertEqual([event["stage"] for event in state["events"]], list(STAGES))
        self.assertEqual(sum("locate_y2m_loading_target.py" in row[0]
                             for row in self.commands), 1)
        self.assertEqual(sum("execute_y2m_checked_hover.py" in row[0]
                             for row in self.commands), 3)
        self.assertEqual(Path(self.commands[-1][1]).name, "initialize_plan")
        self.assertEqual(Path(self.commands[-4][0]).name, "release_y2m_loading_gripper.py")
        self.assertTrue(state["arm_retreat_performed"])
        self.assertTrue(state["loading_completed"])
        self.assertTrue(state["initialization_completed"])
        self.assertGreaterEqual(state["elapsed_s"], state["loading_elapsed_s"])
        self.assertEqual(sum("release_y2m" in row[0] for row in self.commands), 1)
        self.assertFalse(state["human_confirmation_required"])
        close = next(cmd for cmd in self.commands if "close_y2m" in cmd[0])
        self.assertIn("--position-completion", close)

    def test_failure_never_releases_or_continues(self):
        self.fail_stage = "place_execution"
        state = self.run_workflow()
        self.assertEqual(state["status"], "stopped")
        self.assertEqual(state["stage"], "place")
        self.assertFalse(any("release_y2m" in row[0] for row in self.commands))
        count = len(self.commands)
        with self.assertRaises(FileExistsError):
            self.run_workflow()
        self.assertEqual(count, len(self.commands))

    def test_position_completion_advances_without_reclosing(self):
        self.assertEqual(self.run_workflow()["status"], "complete")
        self.assertEqual(sum("close_y2m" in cmd[0] for cmd in self.commands), 1)

    def test_failed_seating_keeps_gripper_closed(self):
        self.fail_stage = "place_execution"
        state = self.run_workflow()
        self.assertEqual(state["status"], "stopped")
        self.assertFalse(any("release_y2m" in row[0] for row in self.commands))

    def test_failed_release_prevents_return_motion(self):
        self.release_confirmed = False
        state = self.run_workflow()
        self.assertEqual(state["stage"], "release")
        self.assertEqual(state["status"], "stopped")
        self.assertFalse(state["arm_retreat_performed"])
        self.assertFalse(any("--fixture-stage" in cmd and
                             cmd[cmd.index("--fixture-stage")+1] in
                             ("return_lift", "return_right")
                             for cmd in self.commands))

    def test_failed_return_preserves_completed_loading_without_retry(self):
        self.fail_stage = "initialize_execution"
        state = self.run_workflow()
        self.assertEqual(state["status"], "stopped")
        self.assertEqual(state["stage"], "initialize")
        self.assertTrue(state["loading_completed"])
        self.assertFalse(state["initialization_completed"])
        self.assertFalse(state["arm_retreat_performed"])
        self.assertEqual(sum("release_y2m" in row[0] for row in self.commands), 1)
        self.assertEqual(sum("execute_y2m" in cmd[0] and
                             Path(cmd[1]).name == "initialize_plan"
                             for cmd in self.commands), 1)

    def test_closure_fault_blocks_transfer_and_release(self):
        self.close_fault = "1"
        self.assertEqual(self.run_workflow()["status"], "stopped")
        self.assertFalse(any("place_execution" in row for cmd in self.commands for row in cmd))
        self.assertFalse(any("release_y2m" in row[0] for row in self.commands))

    def test_unfinished_closure_blocks_transfer(self):
        self.close_outcome = "no_reliable_object_gripped_confirmation_no_lift"
        self.assertEqual(self.run_workflow()["status"], "stopped")
        self.assertFalse(any("place_execution" in row for cmd in self.commands for row in cmd))

    def test_reference_replay_freezes_matching_target(self):
        reference = read(ROOT / self.config["reference_target"])
        source = read(ROOT / self.config["vision_reference"])["frames"][0]
        config = self.config | {"pick_forward_offset_m": 0.}
        target = frozen_target(reference["detections"], source["K"], source["D"], config)
        np.testing.assert_allclose(target["vision_point_m"], reference["vision_point_m"])
        np.testing.assert_allclose(target["hover_reference_m"], reference["hover_reference_m"])
        self.assertAlmostEqual(target["reference_yaw_delta_deg"], 0.)
        self.assertTrue(target["target_frozen"])
        self.assertFalse(target["reacquire_during_approach"])

    def test_missing_or_duplicate_target_rejected(self):
        reference = read(ROOT / self.config["reference_target"])
        source = read(ROOT / self.config["vision_reference"])["frames"][0]
        for detections in ([], reference["detections"]*2):
            with self.assertRaisesRegex(ValueError, "exactly one"):
                frozen_target(detections, source["K"], source["D"], self.config)

    def test_yolo_yaw_rotates_grasp_in_base_frame(self):
        reference = read(ROOT / self.config["reference_target"])
        source = read(ROOT / self.config["vision_reference"])["frames"][0]
        detections = deepcopy(reference["detections"])
        for sign in (-1, 1):
            detections[0]["keypoints"][1][0] = reference["detections"][0]["keypoints"][1][0] + 15*sign
            target = frozen_target(detections, source["K"], source["D"], self.config)
            delta = target["reference_yaw_delta_deg"]
            self.assertGreater(abs(delta), 5.)
            old = horizontal_wrist_rotation(
                Rotation.from_quat(reference["quaternion_xyzw"]).as_matrix())
            new = Rotation.from_quat(target["hover_orientation_xyzw"]).as_matrix()
            yaw = Rotation.from_euler("z", delta, degrees=True).as_matrix()
            np.testing.assert_allclose(new, yaw @ old, atol=1e-12)
            # Relative object/gripper heading is unchanged at the fixture.
            np.testing.assert_allclose(new.T @ yaw, old.T, atol=1e-12)

    def test_failed_capture_actual_yaw_replays_without_hardware(self):
        failed = ROOT / "outputs/y2m_loading_20261209_210149/locate"
        if not failed.exists():
            self.skipTest("Captured regression fixture unavailable")
        source = read(failed / "snapshot.json")
        detections = read(failed / "detections.json")["detections"]
        target = frozen_target(detections, source["K"], source["D"], self.config)
        self.assertAlmostEqual(target["applied_grasp_yaw_delta_deg"], 17.0758236143)
        self.assertTrue(target["target_frozen"])

    def test_new_pixels_update_position_not_old_joint_replay(self):
        reference = read(ROOT / self.config["reference_target"])
        source = read(ROOT / self.config["vision_reference"])["frames"][0]
        detections = deepcopy(reference["detections"])
        detections[0]["keypoints"] = (np.array(detections[0]["keypoints"])+[5, 0]).tolist()
        detections[0]["box"] = (np.array(detections[0]["box"])+[5, 0, 5, 0]).tolist()
        target = frozen_target(detections, source["K"], source["D"], self.config)
        self.assertGreater(np.linalg.norm(np.array(target["vision_point_m"]) -
                                          reference["vision_point_m"]), .001)
        self.assertLess(target["reference_xy_delta_m"], .05)

    def test_target_over_fifty_mm_is_not_rejected_by_trial_radius(self):
        reference = read(ROOT / self.config["reference_target"])
        source = read(ROOT / self.config["vision_reference"])["frames"][0]
        detections = deepcopy(reference["detections"])
        detections[0]["keypoints"] = (np.array(detections[0]["keypoints"])+[80, 0]).tolist()
        detections[0]["box"] = (np.array(detections[0]["box"])+[80, 0, 80, 0]).tolist()
        target = frozen_target(detections, source["K"], source["D"], self.config)
        self.assertGreater(target["reference_xy_delta_m"], .05)
        self.assertTrue(target["target_frozen"])

    def test_jaw_monitor_preserves_tested_status_four_case(self):
        self.assertTrue(jaw_matches(dict(error_code="0", openlen="400", status="4"), "holding"))
        self.assertTrue(jaw_matches(dict(error_code="0", openlen="550", status="6"), "holding"))
        self.assertFalse(jaw_matches(dict(error_code="1", openlen="400", status="4"), "holding"))
        self.assertFalse(jaw_matches(dict(error_code="0", openlen="1000", status="1"), "holding"))
        self.assertTrue(jaw_matches(dict(error_code="0", openlen="1000", status="1"), "open"))
        self.assertTrue(jaw_matches(dict(error_code="0", openlen="1000", status="4",
                                         follow="ok", follow_target="1000"), "open"))

    def test_position_completion_is_explicit_and_not_grip_detection(self):
        values = dict(error_code="0", openlen="400", status="4")
        self.assertIsNone(closure_kind(values))
        self.assertEqual(closure_kind(values, True),
                         "position_reached_object_presence_unverified")
        for state in (dict(values, error_code="1"), dict(values, openlen="403"),
                      dict(values, status="1")):
            self.assertIsNone(closure_kind(state, True))
        self.assertEqual(closure_kind(dict(values, status="6", openlen="550"), True),
                         "object_gripped_reported_not_physically_verified")

    def test_inverse_solution_bounds_use_full_model_range(self):
        import xml.etree.ElementTree as ET
        limits = {"j": ET.fromstring('<limit lower="-3.13" upper="3.13"/>')}
        lower, upper = model_joint_bounds(limits, ["j"])
        np.testing.assert_array_equal(lower, [-3.13])
        np.testing.assert_array_equal(upper, [3.13])

    def test_motion_passes_configurable_planning_budget(self):
        self.config.update(planning_attempts=7, planning_time_s=20.)
        self.output.mkdir()
        LoadingRun(self.output, self.config, command=self.command).motion("hover")
        plan = self.commands[0]
        self.assertEqual(plan[plan.index("--planning-attempts")+1], "7")
        self.assertEqual(plan[plan.index("--planning-time-s")+1], "20.0")

    def test_initialize_moves_only_to_fixture_right(self):
        state = LoadingRun(self.output, self.config, command=self.command).run(
            initialize_only=True)
        self.assertEqual(state["status"], "complete")
        self.assertEqual(state["scope"], "initialize_only")
        self.assertTrue(state["initialization_completed"])
        self.assertEqual([e["stage"] for e in state["events"]],
                         ["initialize_open", "initialize"])
        self.assertEqual(len(self.commands), 3)
        opened, plan, execution = self.commands
        self.assertIn("release_y2m_loading_gripper.py", opened[0])
        self.assertEqual(plan[plan.index("--fixture-stage")+1], "right")
        self.assertEqual(execution[execution.index("--jaw-state")+1], "open")
        self.assertEqual(execution[execution.index("--time-scale")+1], "1.0")

    def test_initialization_never_moves_if_opening_not_confirmed(self):
        self.release_confirmed = False
        state = LoadingRun(self.output, self.config, command=self.command).run(
            initialize_only=True)
        self.assertEqual(state["status"], "stopped")
        self.assertEqual(state["stage"], "initialize_open")
        self.assertEqual(len(self.commands), 1)

    def test_fixture_right_keeps_height_and_forward_distance(self):
        position = np.array([.655, -.1555, .824])
        target = fixture_stage_position(position, "right", .100)
        np.testing.assert_allclose(target-position, [0., -.100, 0.])
        np.testing.assert_allclose(position, [.655, -.1555, .824])
        np.testing.assert_allclose(
            fixture_stage_position(position, "above", .100)-position, [0., 0., .100])

    def test_preplanned_workflow_uses_native_speed_and_one_descent(self):
        self.assertEqual(STAGES, (
            "locate", "plan_cycle", "pick", "close", "place", "release", "initialize"))
        self.run_workflow()
        executions = [cmd for cmd in self.commands if "execute_y2m" in cmd[0]]
        self.assertEqual(len(executions), 3)
        for cmd in executions:
            self.assertEqual(cmd[cmd.index("--time-scale")+1], "1.0")
        descent = next(cmd for cmd in self.commands if "--tip-z-step-m" in cmd)
        self.assertEqual(descent[descent.index("--tip-z-step-m")+1], "-0.120")
        transfer = next(cmd for cmd in self.commands if "--fixture-stage" in cmd and
                        cmd[cmd.index("--fixture-stage")+1] == "above")
        self.assertEqual(transfer[transfer.index("--fixture-offset-base-m")+1:
                                  transfer.index("--fixture-offset-base-m")+4],
                         ["-0.02", "-0.015", "0.0"])

    def test_loading_plans_finish_before_execution_and_return_plans_after_release(self):
        self.run_workflow()
        plan_indices = [i for i, cmd in enumerate(self.commands)
                        if "plan_y2m_hover_trial.py" in cmd[0]]
        execute_indices = [i for i, cmd in enumerate(self.commands)
                           if "execute_y2m_checked_hover.py" in cmd[0]]
        self.assertEqual(len(plan_indices), 6)
        self.assertLess(max(plan_indices[:4]), min(execute_indices))
        release = next(i for i, cmd in enumerate(self.commands) if "release_y2m" in cmd[0])
        self.assertGreater(plan_indices[-1], release)
        plans = [self.commands[i] for i in plan_indices[:4]]
        self.assertNotIn("--start-state", plans[0])
        for index, (before, after) in enumerate(zip(plans, plans[1:])):
            folder = (self.output / "pick_plan" if index == 1 else
                      Path(before[before.index("--output")+1]))
            expected = str(folder / "endpoint_state.json")
            self.assertEqual(after[after.index("--start-state")+1], expected)

    def test_final_plan_failure_prevents_all_motion_and_closure(self):
        self.plan_failure = "fixture_seat_plan"
        state = self.run_workflow()
        self.assertEqual(state["status"], "stopped")
        self.assertEqual(state["stage"], "plan_cycle")
        self.assertFalse(any("execute_y2m" in cmd[0] or "close_y2m" in cmd[0]
                             for cmd in self.commands))

    def test_planning_scene_reuse_is_limited_to_each_preplanning_pair(self):
        self.run_workflow()
        plans = [cmd for cmd in self.commands if "plan_y2m_hover_trial.py" in cmd[0]]
        for first, second in ((plans[0], plans[1]), (plans[2], plans[3])):
            self.assertNotIn("--planning-scene", first)
            directory = first[first.index("--output")+1]
            self.assertEqual(second[second.index("--planning-scene")+1],
                             str(Path(directory) / "planning_scene.json"))
        self.assertNotIn("--planning-scene", plans[-2])
        self.assertEqual(plans[-1][plans[-1].index("--planning-scene")+1],
                         str(self.output / "return_lift_plan/planning_scene.json"))
        executions = [cmd for cmd in self.commands if "execute_y2m" in cmd[0]]
        self.assertTrue(all("--planning-scene" not in cmd for cmd in executions))

    def test_control_commands_share_ros_context_without_subprocess(self):
        from unittest.mock import Mock
        active = [False]
        ros = Mock()
        ros.ok.side_effect = lambda: active[0]
        ros.init.side_effect = lambda: active.__setitem__(0, True)
        module = SimpleNamespace(main=Mock())
        runner = LoadingRun(self.output, self.config)
        self.output.mkdir()
        with patch.dict(sys.modules, {"rclpy": ros}), \
                patch("run_y2m_loading.importlib.import_module", return_value=module), \
                patch("run_y2m_loading.subprocess.run") as subprocess:
            for index in (1, 2):
                runner.run_command(["/tools/execute_y2m_checked_hover.py", "--arg"],
                                   self.output / f"command_{index}.log")
        self.assertEqual(ros.init.call_count, 1)
        self.assertEqual(module.main.call_count, 2)
        self.assertTrue(runner.owns_ros_context)
        subprocess.assert_not_called()

    def test_parallel_place_planning_overlaps_pick_before_join(self):
        calls = []
        runner = LoadingRun(self.output, self.config, command=self.command)
        original = runner.perform
        def perform(stage):
            calls.append(stage)
            if stage != "wait_place":
                original(stage)
        runner.perform = perform
        job = SimpleNamespace(raise_if_failed=lambda: calls.append("poll"),
                              wait=lambda **kwargs: dict(status="complete"),
                              close=lambda: calls.append("worker_closed"))
        def start_job(output):
            calls.append("worker_started")
            runner.prepare_place()
            runner.prepare_return()
            return job
        with patch("run_y2m_loading.BackgroundPlacePlan", side_effect=start_job):
            state = runner.run(mode="parallel")
        self.assertEqual(state["status"], "complete")
        self.assertEqual(state["mode"], "parallel")
        self.assertLess(calls.index("worker_started"), calls.index("pick"))
        self.assertLess(calls.index("close"), calls.index("wait_place"))
        self.assertLess(calls.index("wait_place"), calls.index("place"))
        self.assertEqual(calls[-1], "worker_closed")

    def test_background_failure_never_closes_or_places(self):
        calls = []
        runner = LoadingRun(self.output, self.config, command=self.command)
        def fail():
            raise RuntimeError("background planning failed")
        job = SimpleNamespace(raise_if_failed=fail, close=lambda: calls.append("closed"))
        with patch("run_y2m_loading.BackgroundPlacePlan", return_value=job):
            state = runner.run(mode="parallel")
        self.assertEqual(state["status"], "stopped")
        self.assertEqual(state["stage"], "pick")
        self.assertFalse(any("execute_y2m" in cmd[0] or "close_y2m" in cmd[0]
                             for cmd in self.commands))
        self.assertEqual(calls, ["closed"])

    def test_parallel_worker_is_running_during_pick_and_joined_before_place(self):
        active, pick_seen = threading.Event(), threading.Event()
        finished = threading.Event()
        errors = []
        runner = LoadingRun(self.output, self.config)
        original_command = self.command

        def command(argv, log):
            if "execute_y2m_checked_hover" in str(argv[0]):
                if Path(argv[1]).name == "pick_plan":
                    self.assertTrue(active.wait(3.))
                    self.assertFalse(finished.is_set())
                    pick_seen.set()
                else:
                    self.assertTrue(finished.is_set())
            original_command(argv, log)

        runner.command = command

        def work():
            try:
                active.set()
                if not pick_seen.wait(3.):
                    raise RuntimeError("Pick never overlapped the planning worker")
                runner.prepare_place()
                runner.prepare_return()
            except Exception as error:
                errors.append(error)
            finally:
                finished.set()

        thread = threading.Thread(target=work)

        def wait(**kwargs):
            thread.join(3.)
            if thread.is_alive() or errors:
                raise RuntimeError(f"Worker did not finish: {errors}")
            return dict(status="complete")

        def start(output):
            thread.start()
            return SimpleNamespace(raise_if_failed=lambda: None, wait=wait,
                                   close=lambda: thread.join(3.))

        with patch("run_y2m_loading.BackgroundPlacePlan", side_effect=start):
            state = runner.run(mode="parallel")
        self.assertEqual(state["status"], "complete", state.get("error"))
        self.assertTrue(pick_seen.is_set())
        self.assertFalse(errors)

    def test_parallel_join_failure_holds_part_without_placing_or_release(self):
        runner = LoadingRun(self.output, self.config, command=self.command)
        def wait():
            raise RuntimeError("planning failed after pick")
        job = SimpleNamespace(raise_if_failed=lambda: None, wait=wait, close=lambda: None)
        with patch("run_y2m_loading.BackgroundPlacePlan", return_value=job):
            state = runner.run(mode="parallel")
        self.assertEqual(state["stage"], "wait_place")
        self.assertEqual(state["status"], "stopped")
        self.assertTrue(any("close_y2m" in cmd[0] for cmd in self.commands))
        self.assertFalse(any("place_execution" in row for cmd in self.commands for row in cmd))
        self.assertFalse(any("release_y2m" in cmd[0] for cmd in self.commands))

    def test_parallel_return_uses_predicted_seat_endpoint_and_existing_scene(self):
        runner = LoadingRun(self.output, self.config, command=self.command)
        job = SimpleNamespace(raise_if_failed=lambda: None,
                              wait=lambda **kwargs: dict(status="complete"), close=lambda: None)
        def start(output):
            runner.prepare_place()
            runner.prepare_return()
            return job
        with patch("run_y2m_loading.BackgroundPlacePlan", side_effect=start):
            state = runner.run(mode="parallel")
        self.assertEqual(state["status"], "complete")
        plans = [cmd for cmd in self.commands if "plan_y2m_hover_trial.py" in cmd[0]]
        lifted, returned = plans[-2:]
        self.assertEqual(lifted[lifted.index("--start-state")+1],
                         str(self.output / "place_plan/endpoint_state.json"))
        self.assertEqual(lifted[lifted.index("--planning-scene")+1],
                         str(self.output / "fixture_above_plan/planning_scene.json"))
        self.assertEqual(returned[returned.index("--start-state")+1],
                         str(self.output / "return_lift_plan/endpoint_state.json"))
        self.assertEqual(lifted[lifted.index("--fixture-stage")+1], "return_lift")
        self.assertEqual(returned[returned.index("--fixture-stage")+1], "return_right")
        return_execution = self.commands[-1]
        self.assertEqual(return_execution[return_execution.index("--jaw-state")+1], "open")
        self.assertEqual(len(plans), 6)

    def test_full_cycle_explicit_points_reach_every_loading_planner(self):
        points = read(ROOT / "docs/y2m_full_cycle_trial.json")["business_points"]
        self.config["cycle_points"] = {
            name: points[name] for name in ("fixture_place", "right_home")}
        state = self.run_workflow()
        self.assertEqual(state["status"], "complete")
        plans = [c for c in self.commands if "plan_y2m_hover_trial.py" in c[0]]
        self.assertEqual(len(plans), 6)
        for argv in plans:
            self.assertEqual(argv[argv.index("--cycle-config")+1],
                             str(self.output / "config.json"))
        self.assertEqual(read(self.output / "config.json")["cycle_points"],
                         self.config["cycle_points"])

    def test_return_lift_failure_prevents_sideways_move(self):
        self.plan_failure = "return_lift_plan"
        state = self.run_workflow()
        self.assertTrue(state["loading_completed"])
        self.assertEqual(state["status"], "stopped")
        self.assertFalse(any("return_right" in cmd for cmd in self.commands))
        self.assertFalse(any(Path(cmd[1]).name == "initialize_plan"
                             for cmd in self.commands if "execute_y2m" in cmd[0]))

    def test_background_return_failure_does_not_repeat_or_block_completed_placement(self):
        runner = LoadingRun(self.output, self.config, command=self.command)
        def wait(**kwargs):
            if kwargs.get("stage") == "return":
                raise RuntimeError("Return plan failed")
            return dict(status="complete")
        job = SimpleNamespace(raise_if_failed=lambda: None, wait=wait, close=lambda: None)
        def start(output):
            runner.prepare_place()
            return job
        with patch("run_y2m_loading.BackgroundPlacePlan", side_effect=start):
            state = runner.run(mode="parallel")
        self.assertEqual(state["status"], "stopped")
        self.assertEqual(state["stage"], "initialize")
        self.assertTrue(state["loading_completed"])
        self.assertFalse(state["initialization_completed"])
        self.assertEqual(sum("release_y2m" in cmd[0] for cmd in self.commands), 1)
        self.assertFalse(any(Path(cmd[1]).name == "initialize_plan"
                             for cmd in self.commands if "execute_y2m" in cmd[0]))

    def test_merged_hover_is_already_horizontal(self):
        reference = read(ROOT / self.config["reference_target"])
        source = read(ROOT / self.config["vision_reference"])["frames"][0]
        target = frozen_target(reference["detections"], source["K"], source["D"], self.config)
        rotation = Rotation.from_quat(target["hover_orientation_xyzw"]).as_matrix()
        self.assertTrue(target["hover_is_horizontal"])
        self.assertAlmostEqual(abs(rotation[2, 0]), 1.)

    def test_fixture_offset_applies_to_above_seat_and_initialize(self):
        position = np.array([.655, -.1555, .824])
        offset = self.config["fixture_offset_base_m"]
        for stage, local in (("above", [0., 0., .1]), ("seated", [0., 0., 0.]),
                             ("right", [0., -.1, 0.])):
            np.testing.assert_allclose(
                fixture_stage_position(position, stage, .1, offset),
                position+np.array(offset)+local)

    def test_captured_399_opening_passes_without_ignoring_faults(self):
        observed = dict(error_code="0", openlen="399", status="4")
        self.assertTrue(jaw_matches(observed, "holding"))
        self.assertEqual(closure_kind(observed, True),
                         "position_reached_object_presence_unverified")
        self.assertFalse(jaw_matches(dict(observed, error_code="1"), "holding"))
        self.assertFalse(jaw_matches(dict(observed, openlen="397"), "holding"))

    def test_pick_forward_offset_follows_fingers_only(self):
        reference = read(ROOT / self.config["reference_target"])
        source = read(ROOT / self.config["vision_reference"])["frames"][0]
        for delta in (0., 12.):
            detections = deepcopy(reference["detections"])
            detections[0]["keypoints"][1][0] += delta
            before_config = deepcopy(self.config)
            plain = frozen_target(detections, source["K"], source["D"],
                                  self.config | {"pick_forward_offset_m": 0.})
            shifted = frozen_target(detections, source["K"], source["D"], self.config)
            forward = Rotation.from_quat(shifted["hover_orientation_xyzw"]).apply([0, 0, .02])
            np.testing.assert_allclose(np.array(shifted["hover_reference_m"]) -
                                       plain["hover_reference_m"], forward, atol=1e-12)
            np.testing.assert_allclose(np.array(shifted["grasp_reference_m"]) -
                                       shifted["vision_point_m"], forward, atol=1e-12)
            self.assertAlmostEqual(np.linalg.norm(forward), .02)
            self.assertAlmostEqual(forward[2], 0.)
            self.assertEqual(shifted["vision_point_m"], plain["vision_point_m"])
            self.assertEqual(self.config, before_config)
            self.assertEqual(self.config["fixture_offset_base_m"], [-.02, -.015, 0.])

    def test_nonfinite_pick_offset_rejected(self):
        reference = read(ROOT / self.config["reference_target"])
        source = read(ROOT / self.config["vision_reference"])["frames"][0]
        with self.assertRaisesRegex(ValueError, "finite"):
            frozen_target(reference["detections"], source["K"], source["D"],
                          self.config | {"pick_forward_offset_m": float("nan")})


if __name__ == "__main__":
    unittest.main()
