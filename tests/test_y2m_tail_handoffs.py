"""Tail handoffs preserve geometry, jaw stops and fail-stop semantics offline."""

from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ros2_ws/tools"))

from run_y2m_loading import read, save
from run_y2m_full_cycle import FullCycle, main
from y2m_cycle_geometry import arm_joints, candidate_targets, tail_steps
from y2m_tail_handoffs import GROUPS, execution_steps, prepare_handoffs
from y2m_trajectory_chain import endpoint_state


def duration_ns(trajectory):
    stamp = trajectory["joint_trajectory"]["points"][-1]["time_from_start"]
    return stamp["sec"]*10**9+stamp["nanosec"]


class TailHandoffTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name)
        self.loading = read(ROOT / "docs/y2m_loading_trial.json")
        self.cycle = read(ROOT / "docs/y2m_full_cycle_trial.json")
        source = ROOT / "outputs/y2m_full_cycle_20261211_204845"
        self.state = read(source / "tail_initial_state.json")
        self.steps = tail_steps(candidate_targets(
            self.loading, self.cycle, self.state, ROOT), homes_ready=True)
        self.source = source

    def plans(self, members=None, *, stationary=False):
        state = deepcopy(self.state)
        selected = [s for s in self.steps if s["kind"] == "motion"
                    and (members is None or s["name"] in members)]
        for step in selected:
            names = arm_joints(step["arm"])
            values = dict(zip(state["joint_state"]["name"], state["joint_state"]["position"]))
            before = [values[n] for n in names]
            after = [q+(0. if stationary else .001) for q in before]
            trajectory = dict(joint_trajectory=dict(
                joint_names=names, points=[
                    dict(positions=q, velocities=[0.]*7, accelerations=[0.]*7,
                         time_from_start=dict(sec=i, nanosec=0))
                    for i, q in enumerate((before, after))]))
            directory = self.output / (step["name"]+"_plan")
            directory.mkdir()
            save(directory / "start_state.json", state)
            save(directory / "trajectory.json", trajectory)
            state = endpoint_state(state, trajectory)
            save(directory / "endpoint_state.json", state)
            save(directory / "report.json", dict(
                operation=step["name"], arm=step["arm"], plan_code=1,
                endpoint_valid=True, model_sha256="model",
                no_motion_required=stationary))

    def test_eleven_motions_become_four_with_two_unchanged_jaw_stops(self):
        result = execution_steps(self.steps)
        self.assertEqual([s["name"] for s in result], [
            "left_process", "unload_approach", "unload_close",
            "unload_transfer", "output_release", "unload_retreat"])
        self.assertEqual([s["jaw_state"] for s in result if s["kind"] == "motion"],
                         ["open", "open", "holding", "open"])
        self.assertEqual(self.steps, tail_steps(candidate_targets(
            self.loading, self.cycle, self.state, ROOT), homes_ready=True))

    def test_offline_cli_matches_actual_setup_and_tail_action_counts(self):
        reports = []
        for args in ([], ["--tail-actions", "separate"]):
            with patch("builtins.print") as output:
                main(args)
            reports.append(json.loads(output.call_args.args[0]))
        chained, separate = reports
        self.assertFalse(chained["hardware_access"])
        self.assertEqual(len(chained["setup_steps"]), 2)
        self.assertEqual(sum(s["kind"] == "motion" for s in chained["tail_execution_steps"]), 4)
        self.assertEqual(sum(s["kind"] == "motion" for s in separate["tail_execution_steps"]), 11)
        self.assertEqual(chained["tail"], separate["tail"])
        self.assertEqual(chained["targets"], separate["targets"])

    def test_partial_or_interrupted_group_is_not_combined(self):
        self.assertEqual(execution_steps(self.steps[:2]), self.steps[:2])
        interrupted = self.steps[:2]+[dict(name="pause", kind="release")]+self.steps[2:4]
        self.assertEqual(execution_steps(interrupted), interrupted)

    def test_no_merge_across_arm_or_jaw_change(self):
        for change in (dict(arm="right"), dict(jaw_state="holding"), dict(kind="release")):
            steps = deepcopy(self.steps)
            steps[1].update(change)
            with self.assertRaisesRegex(ValueError, "handoff"):
                execution_steps(steps)

    def test_separate_mode_has_no_new_plans_or_changed_steps(self):
        self.assertEqual(prepare_handoffs(self.output, self.steps, mode="separate"), self.steps)
        self.assertEqual(read(self.output / "tail_execution_steps.json"), self.steps)
        self.assertFalse(list(self.output.glob("*_plan")))

    def test_group_keeps_every_knot_duration_and_full_state_endpoint(self):
        self.plans()
        prepare_handoffs(self.output, self.steps)
        for name, members in GROUPS:
            sources = [read(self.output / (m+"_plan/trajectory.json")) for m in members]
            combined = read(self.output / (name+"_plan/trajectory.json"))
            self.assertEqual(duration_ns(combined), sum(map(duration_ns, sources)))
            expected = deepcopy(sources[0]["joint_trajectory"]["points"])
            for source in sources[1:]:
                expected.extend(source["joint_trajectory"]["points"][1:])
            actual = combined["joint_trajectory"]["points"]
            self.assertEqual([p["positions"] for p in actual],
                             [p["positions"] for p in expected])
            self.assertEqual([p["velocities"] for p in actual],
                             [p["velocities"] for p in expected])
            self.assertEqual(read(self.output / (name+"_plan/start_state.json")),
                             read(self.output / (members[0]+"_plan/start_state.json")))
            self.assertEqual(read(self.output / (name+"_plan/endpoint_state.json")),
                             read(self.output / (members[-1]+"_plan/endpoint_state.json")))
            report = read(self.output / (name+"_plan/report.json"))
            self.assertEqual(len(report["junctions"]), len(members)-1)
            self.assertTrue(report["final_endpoint_settling_required"])
            self.assertTrue(report["full_path_recheck_required_before_execution"])
            self.assertEqual(report["added_dwell_s"], 0.)

    def test_rejects_failed_wrong_arm_or_mixed_model_source(self):
        members = GROUPS[0][1]
        self.plans(members)
        file = self.output / (members[1]+"_plan/report.json")
        original = read(file)
        for change in (dict(plan_code=-1), dict(endpoint_valid=False),
                       dict(error="failed"), dict(arm="right"), dict(model_sha256="other")):
            save(file, original | change)
            with self.assertRaises(ValueError):
                prepare_handoffs(self.output, self.steps[:4])
            self.assertFalse((self.output / "left_process_plan").exists())
        save(file, original)

    def test_rejects_nonmoving_joint_discontinuity(self):
        members = GROUPS[0][1]
        self.plans(members)
        directory = self.output / (members[1]+"_plan")
        for file in ("start_state.json", "endpoint_state.json"):
            state = read(directory / file)
            slot = state["joint_state"]["name"].index("head_joint2")
            state["joint_state"]["position"][slot] += .001
            save(directory / file, state)
        with self.assertRaisesRegex(ValueError, "full-state"):
            prepare_handoffs(self.output, self.steps[:4])

    def test_rejects_source_start_or_endpoint_mismatch(self):
        members = GROUPS[0][1]
        self.plans(members)
        file = self.output / (members[0]+"_plan/trajectory.json")
        original = read(file)
        for index in (0, -1):
            changed = deepcopy(original)
            changed["joint_trajectory"]["points"][index]["positions"][0] += .01
            save(file, changed)
            with self.assertRaises(ValueError):
                prepare_handoffs(self.output, self.steps[:4])
        save(file, original)

    def test_stationary_group_never_becomes_motion(self):
        self.plans(GROUPS[0][1], stationary=True)
        prepare_handoffs(self.output, self.steps[:4])
        self.assertTrue(read(self.output / "left_process_plan/report.json")["no_motion_required"])

    def test_success_completes_tasks_only_after_whole_groups(self):
        self.plans()
        steps = prepare_handoffs(self.output, self.steps)
        order = []
        def command(argv, log):
            result = Path(argv[argv.index("--output")+1])
            result.mkdir()
            order.append(result.name.removesuffix("_execution"))
            save(result / "execution.json", dict(outcome="action_succeeded_endpoint_matched"))
        workflow = FullCycle(self.output, self.loading, self.cycle, command=command)
        report = dict(status="running", tasks_completed={}, events=[])
        with patch.object(workflow.driver, "perform", side_effect=lambda name: order.append(name)):
            workflow.execute_tail(steps, report)
        self.assertEqual(order, ["left_process", "unload_approach", "close",
                                 "unload_transfer", "release", "unload_retreat"])
        self.assertTrue(report["left_simulation_completed"])
        self.assertTrue(report["tasks_completed"]["fastening"])
        self.assertTrue(report["tasks_completed"]["unloading"])
        self.assertTrue(report["unloading_released"])
        self.assertTrue(report["returned_both_arms"])
        self.assertEqual(report["events"][0]["source_stages"], list(GROUPS[0][1]))

    def test_failed_group_never_commands_later_jaw_or_claims_task_complete(self):
        self.plans()
        steps = prepare_handoffs(self.output, self.steps)
        def command(argv, log):
            result = Path(argv[argv.index("--output")+1])
            result.mkdir()
            save(result / "execution.json", dict(outcome="stopped_or_blocked", error="tracking"))
        workflow = FullCycle(self.output, self.loading, self.cycle, command=command)
        report = dict(status="running", tasks_completed={}, events=[])
        with patch.object(workflow.driver, "perform") as jaw:
            with self.assertRaisesRegex(RuntimeError, "tracking"):
                workflow.execute_tail(steps, report)
        jaw.assert_not_called()
        self.assertEqual(report["events"], [])
        self.assertEqual(report["tasks_completed"], {})
        self.assertNotIn("returned_both_arms", report)

    def test_recorded_full_cycle_plans_replay_without_hardware(self):
        for step in self.steps:
            if step["kind"] == "motion":
                shutil.copytree(self.source / (step["name"]+"_plan"),
                                self.output / (step["name"]+"_plan"))
        result = prepare_handoffs(self.output, self.steps)
        self.assertEqual(sum(s["kind"] == "motion" for s in result), 4)
        for name, members in GROUPS:
            actual = read(self.output / (name+"_plan/trajectory.json"))
            expected = sum(duration_ns(read(self.source / (m+"_plan/trajectory.json")))
                           for m in members)
            self.assertEqual(duration_ns(actual), expected)


if __name__ == "__main__":
    unittest.main()
