"""Seven independent points and three closed tasks, without hardware access."""

from copy import deepcopy
from contextlib import redirect_stdout
import io
import json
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
from run_y2m_full_cycle import FullCycle, main, completed_loading_source
from y2m_cycle_geometry import candidate_targets, pose_matrix, tail_steps, validate_cycle_config
from plan_y2m_hover_trial import configured_fixture_target
from y2m_cycle_planner import CyclePlanner


class ClosedTaskTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name)
        self.cycle = read(ROOT / "docs/y2m_full_cycle_trial.json")
        self.loading = read(ROOT / self.cycle["loading_config"])
        self.state = read(ROOT / "outputs/y2m_full_cycle_20261211_184202/tail_initial_state.json")

    def targets(self, config=None):
        return candidate_targets(self.loading, config or self.cycle, self.state, ROOT)

    def test_seven_points_are_named_and_all_six_fixed_coordinates_are_preserved(self):
        points = self.cycle["business_points"]
        self.assertEqual(len(points), 7)
        self.assertEqual(points["first_pick"], {"source": "yolo_once"})
        targets = self.targets()
        for name in set(points)-{"first_pick"}:
            np.testing.assert_allclose(pose_matrix(targets[name]), pose_matrix(points[name]))
        self.assertNotEqual(targets["fixture_pick"]["position_m"],
                            targets["fixture_place"]["position_m"])

    def test_changing_each_primary_point_does_not_move_other_primary_points(self):
        original = self.targets()
        for name in self.cycle["business_points"]:
            if name == "first_pick":
                continue
            changed = deepcopy(self.cycle)
            changed["business_points"][name]["position_m"][1] += .01
            actual = self.targets(changed)
            for other in self.cycle["business_points"]:
                if other not in ("first_pick", name):
                    self.assertEqual(actual[other], original[other])
            self.assertAlmostEqual(
                actual[name]["position_m"][1]-original[name]["position_m"][1], .01)

    def test_output_moves_right_50mm_only_including_approach_and_rise(self):
        previous = deepcopy(self.cycle)
        previous["business_points"]["output_place"]["position_m"][1] += .05
        before, after = self.targets(previous), self.targets()
        for name in before:
            expected = pose_matrix(before[name])
            if name in ("output_place", "output_place_above"):
                expected[1, 3] -= .05
            np.testing.assert_allclose(pose_matrix(after[name]), expected, atol=1e-12)
        steps = {s["name"]: s for s in tail_steps(after, homes_ready=True)}
        for name in ("output_above", "output_rise"):
            self.assertEqual(steps[name]["target"], after["output_place_above"])
        self.assertEqual(steps["output_descend"]["target"], after["output_place"])

    def test_left_home_moves_right_50mm_without_changing_other_points(self):
        previous = deepcopy(self.cycle)
        previous["business_points"]["left_home"]["position_m"][1] += .05
        before, after = self.targets(previous), self.targets()
        for name in before:
            expected = pose_matrix(before[name])
            if name == "left_home":
                expected[1, 3] -= .05
            np.testing.assert_allclose(pose_matrix(after[name]), expected, atol=1e-12)
        steps = {s["name"]: s for s in tail_steps(after)}
        self.assertEqual(steps["left_home"]["target"], after["left_home"])
        self.assertEqual(steps["left_return"]["target"], after["left_home"])
        self.assertEqual(self.cycle["velocity_scale"], 1.)
        self.assertEqual(self.cycle["acceleration_scale"], 1.)

    def test_left_home_direction_correction_moves_left_100mm_from_last_revision(self):
        previous = deepcopy(self.cycle)
        snapshot = read(ROOT / "outputs/y2m_left_home_right50_review_20261211_195752/cycle_config.json")
        previous["business_points"]["left_home"]["position_m"][1] = (
            snapshot["business_points"]["left_home"]["position_m"][1])
        before, after = self.targets(previous), self.targets()
        for name in before:
            expected = pose_matrix(before[name])
            if name == "left_home":
                expected[1, 3] += .10
            np.testing.assert_allclose(pose_matrix(after[name]), expected, atol=1e-12)
        steps = {s["name"]: s for s in tail_steps(after)}
        self.assertEqual(steps["left_home"]["target"], after["left_home"])
        self.assertEqual(steps["left_return"]["target"], after["left_home"])

    def test_left_home_raises_50mm_without_moving_work_or_pick_place_points(self):
        previous = deepcopy(self.cycle)
        previous["business_points"]["left_home"]["position_m"][2] = .904039445593766
        before, after = self.targets(previous), self.targets()
        for name in before:
            expected = pose_matrix(before[name])
            if name == "left_home":
                expected[2, 3] += .05
            np.testing.assert_allclose(pose_matrix(after[name]), expected, atol=1e-12)
        steps = {s["name"]: s for s in tail_steps(after)}
        self.assertEqual(steps["left_home"]["target"], after["left_home"])
        self.assertEqual(steps["left_return"]["target"], after["left_home"])
        self.assertEqual(self.cycle["velocity_scale"], 1.)
        self.assertEqual(self.cycle["acceleration_scale"], 1.)

    def test_explicit_points_reject_missing_or_invalid_point(self):
        for name in self.cycle["business_points"]:
            changed = deepcopy(self.cycle)
            del changed["business_points"][name]
            with self.assertRaises(ValueError):
                validate_cycle_config(changed)
        changed = deepcopy(self.cycle)
        changed["business_points"]["right_home"]["position_m"][0] = float("nan")
        with self.assertRaises(ValueError):
            validate_cycle_config(changed)

    def test_tail_has_two_complete_tasks_without_repeat_setup(self):
        targets = self.targets()
        steps = tail_steps(targets, homes_ready=True)
        names = [s["name"] for s in steps]
        self.assertEqual(names[0], "left_above")
        self.assertNotIn("right_park", names)
        self.assertNotIn("left_home", names)
        self.assertLess(names.index("left_return"), names.index("unload_above"))
        self.assertEqual(names[-1], "right_return")
        by_name = {s["name"]: s for s in steps}
        self.assertEqual(by_name["left_return"]["target"], targets["left_home"])
        self.assertEqual(by_name["right_return"]["target"], targets["right_home"])
        self.assertEqual(by_name["unload_descend"]["target"], targets["fixture_pick"])
        self.assertEqual(by_name["output_descend"]["target"], targets["output_place"])

    def test_loading_fixture_and_return_use_same_registry_not_old_100mm_home(self):
        points = self.cycle["business_points"]
        seat = pose_matrix(points["fixture_place"])
        initial = seat.copy()
        lifted, _ = configured_fixture_target(seat, "return_lift", .1, [0., 0., 0.],
                                              initial, points)
        initial[:3, 3] = lifted
        home, rotation = configured_fixture_target(
            seat, "return_right", .1, [0., 0., 0.], initial, points)
        np.testing.assert_allclose(home, points["right_home"]["position_m"])
        np.testing.assert_allclose(rotation, pose_matrix(points["right_home"])[:3, :3])
        fixture, _ = configured_fixture_target(
            seat, "seated", .1, [0., 0., 0.], initial, points)
        np.testing.assert_allclose(fixture, points["fixture_place"]["position_m"])
        self.assertFalse(np.allclose(fixture, points["fixture_pick"]["position_m"]))

    def test_tail_returns_use_each_arms_initial_joint_state(self):
        run = FullCycle(self.output, self.loading, self.cycle)
        planner = SimpleNamespace(plan=lambda step, state, scene, output: deepcopy(state))
        steps = run.prepare_tail(planner, self.state, object(), homes_ready=True)
        for step in steps:
            if step["name"] in ("left_return", "right_return"):
                self.assertEqual(step["goal_joint_state"], self.state["joint_state"])

    def test_fresh_execution_initializes_both_arms_before_loading(self):
        output = self.output / "fresh"
        planner = Mock()
        order = []
        configs = []
        def load(runner, **kwargs):
            order.append("loading")
            configs.append(runner.config)
            runner.output.mkdir()
            (runner.output / "locate").mkdir()
            save(runner.output / "locate/target.json", dict(
                target_frozen=True, grasp_reference_m=[.8, 0., .8]))
            return dict(status="complete", initialization_completed=True, elapsed_s=20.)
        def tail(run, planner, state, scene, *, homes_ready, first_pick_reference=None):
            self.assertTrue(homes_ready)
            self.assertEqual(first_pick_reference["source"], "test_measured_pick")
            order.append("tail_plan")
            return []
        with patch.dict("os.environ", {"ROS_DOMAIN_ID": "25", "ROS_LOCALHOST_ONLY": "0"}), \
                patch("run_y2m_full_cycle.FullCycle.prepare_homes",
                      side_effect=lambda *args: ([], self.state)), \
                patch("run_y2m_full_cycle.FullCycle.execute_homes",
                      side_effect=lambda steps: order.append("homes")), \
                patch("run_y2m_full_cycle.first_pick_height_reference", return_value=dict(
                    tool_reference_z_m=self.loading["plane_z_m"], source="test_measured_pick")), \
                patch("run_y2m_full_cycle.LoadingRun.run", autospec=True, side_effect=load), \
                patch("run_y2m_full_cycle.FullCycle.prepare_tail", autospec=True, side_effect=tail), \
                patch("run_y2m_full_cycle.FullCycle.execute_tail",
                      side_effect=lambda steps, report: report.update(status="complete")), \
                patch("rosidl_runtime_py.convert.message_to_ordereddict", return_value=self.state), \
                patch.dict(sys.modules, {"y2m_cycle_planner": SimpleNamespace(
                    CyclePlanner=Mock(return_value=planner))}):
            main(["--execute", "--output", str(output)])
        self.assertEqual(order, ["homes", "loading", "tail_plan"])
        self.assertEqual(configs[0]["cycle_points"]["right_home"],
                         self.cycle["business_points"]["right_home"])
        self.assertEqual(configs[0]["cycle_points"]["fixture_place"],
                         self.cycle["business_points"]["fixture_place"])
        self.assertTrue(read(output / "business_points.json")["first_pick"]["target_frozen"])

    def test_initialization_failure_never_starts_loading(self):
        output = self.output / "failed_setup"
        planner = Mock()
        with patch.dict("os.environ", {"ROS_DOMAIN_ID": "25", "ROS_LOCALHOST_ONLY": "0"}), \
                patch("run_y2m_full_cycle.FullCycle.prepare_homes",
                      side_effect=RuntimeError("No checked home path")), \
                patch("run_y2m_full_cycle.LoadingRun.run") as load, \
                patch("run_y2m_full_cycle.FullCycle.execute_homes") as execute, \
                patch("rosidl_runtime_py.convert.message_to_ordereddict", return_value=self.state), \
                patch.dict(sys.modules, {"y2m_cycle_planner": SimpleNamespace(
                    CyclePlanner=Mock(return_value=planner))}):
            with self.assertRaises(SystemExit):
                main(["--execute", "--output", str(output)])
        load.assert_not_called()
        execute.assert_not_called()

    def test_initialize_only_executes_homes_without_loading_or_tail_or_gripper(self):
        output = self.output / "initialize_only"
        planner = Mock()
        with patch.dict("os.environ", {"ROS_DOMAIN_ID": "25", "ROS_LOCALHOST_ONLY": "0"}), \
                patch("run_y2m_full_cycle.FullCycle.prepare_homes",
                      return_value=([], self.state)), \
                patch("run_y2m_full_cycle.FullCycle.execute_homes") as homes, \
                patch("run_y2m_full_cycle.LoadingRun.run") as load, \
                patch("run_y2m_full_cycle.FullCycle.prepare_tail") as tail, \
                patch("run_y2m_full_cycle.LoadingRun.perform") as grip, \
                patch("rosidl_runtime_py.convert.message_to_ordereddict", return_value=self.state), \
                patch.dict(sys.modules, {"y2m_cycle_planner": SimpleNamespace(
                    CyclePlanner=Mock(return_value=planner))}):
            main(["--initialize-only", "--execute", "--output", str(output)])
        homes.assert_called_once()
        load.assert_not_called()
        tail.assert_not_called()
        grip.assert_not_called()
        report = read(output / "workflow.json")
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["scope"], "initialize_both_only")
        self.assertTrue(report["both_arms_initialized"])
        self.assertFalse(report["gripper_commanded"])
        self.assertFalse(any(report["tasks_completed"].values()))
        self.assertFalse((output / "loading").exists())

    def test_initialize_only_without_execute_is_offline_and_lists_only_both_homes(self):
        stream = io.StringIO()
        with redirect_stdout(stream), patch("run_y2m_full_cycle.LoadingRun.run") as load:
            main(["--initialize-only"])
        report = json.loads(stream.getvalue())
        self.assertFalse(report["hardware_access"])
        self.assertEqual(set(report["targets"]), {"left_home", "right_home"})
        self.assertEqual([s["name"] for s in report["steps"]], ["right_park", "left_home"])
        load.assert_not_called()

    def test_initialize_only_rejects_continuation_or_tail_planning_before_actions(self):
        with patch("run_y2m_full_cycle.FullCycle.execute_homes") as homes:
            for option in (["--continue-from", "unused"], ["--plan-tail-only"]):
                with self.assertRaises(SystemExit):
                    main(["--initialize-only", "--execute", *option])
        homes.assert_not_called()

    def test_latest_no_action_handoff_failure_reuses_completed_withdrawal(self):
        source = ROOT / "outputs/y2m_full_cycle_20261211_184202"
        if not source.exists():
            self.skipTest("Captured post-withdrawal handoff unavailable")
        path, loaded = completed_loading_source(source, self.loading)
        self.assertEqual(path, source / "withdrawal")
        self.assertTrue(loaded["initialization_completed"])

    def test_scene_handoff_waits_for_driver_match_and_uses_measured_positions(self):
        import time
        from sensor_msgs.msg import JointState
        from moveit_msgs.msg import PlanningScene
        names = [f"{arm}_tl_robot_joint{i}" for arm in ("left", "right") for i in range(1, 8)]
        message = JointState(name=names, position=[.123]*14)
        message.header.stamp.sec, message.header.stamp.nanosec = divmod(time.time_ns(), 10**9)
        stale, coherent = PlanningScene(), PlanningScene()
        stale.robot_state.joint_state = JointState(name=names, position=[.10]*14)
        coherent.robot_state.joint_state = JointState(
            name=names+["torso_lift_joint"], position=[.1231]*14+[.33])
        planner = CyclePlanner.__new__(CyclePlanner)
        planner.node, planner.rclpy = Mock(), Mock()
        planner.scene = Mock(side_effect=[stale, coherent])
        def subscribe(kind, topic, callback, qos):
            callback(message)
            return "subscription"
        planner.node.create_subscription.side_effect = subscribe
        result = planner.synchronized_scene()
        self.assertEqual(planner.scene.call_count, 2)
        self.assertEqual(list(result.robot_state.joint_state.position), [.123]*14+[.33])
        planner.node.destroy_subscription.assert_called_once_with("subscription")

    def test_missing_driver_handoff_stops_and_destroys_subscription(self):
        from moveit_msgs.msg import PlanningScene
        planner = CyclePlanner.__new__(CyclePlanner)
        planner.node, planner.rclpy = Mock(), Mock()
        planner.scene = Mock(return_value=PlanningScene())
        times = iter(range(20))
        with patch("y2m_cycle_planner.time.monotonic", side_effect=lambda: next(times)):
            with self.assertRaisesRegex(RuntimeError, "did not synchronize"):
                planner.synchronized_scene()
        planner.node.destroy_subscription.assert_called_once()

