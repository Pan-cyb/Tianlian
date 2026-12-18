"""Fixture backshift, measured first-pick table height and unscaled cycle timing."""

from copy import deepcopy
from pathlib import Path
import inspect
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ros2_ws/tools"))
from run_y2m_loading import read, save
from run_y2m_full_cycle import first_pick_height_reference, FullCycle
from y2m_cycle_geometry import candidate_targets, pose_matrix, make_fk, validate_cycle_config
from y2m_cycle_planner import CyclePlanner


class TablePlacementTests(unittest.TestCase):
    def setUp(self):
        self.cycle = read(ROOT / "docs/y2m_full_cycle_trial.json")
        self.loading = read(ROOT / self.cycle["loading_config"])
        self.source = ROOT / "outputs/y2m_full_cycle_20261211_193848"
        self.state = read(self.source / "loading/pick_plan/endpoint_state.json")
        self.offset = np.array(read(ROOT / self.loading["tip_model"])[
            "modeled_fingertip_midpoint_in_wrist_m"])

    def targets(self, cycle=None, height=None):
        return candidate_targets(self.loading, cycle or self.cycle, self.state, ROOT,
                                 first_pick_tool_z_m=height)

    def test_fixture_placement_retracts_5mm_without_affecting_other_points(self):
        previous = deepcopy(self.cycle)
        previous["business_points"]["fixture_place"]["position_m"][0] = .649989456337717
        before, after = self.targets(previous), self.targets()
        for name in before:
            expected = pose_matrix(before[name])
            if name in ("fixture_place", "fixture_place_above"):
                expected[0, 3] -= .005
            np.testing.assert_allclose(pose_matrix(after[name]), expected, atol=1e-12)

    def test_fixture_place_moves_forward_5mm_from_previous_revision_only(self):
        previous = deepcopy(self.cycle)
        previous["business_points"]["fixture_place"]["position_m"][0] -= .005
        before, after = self.targets(previous), self.targets()
        for name in before:
            expected = pose_matrix(before[name])
            if name in ("fixture_place", "fixture_place_above"):
                expected[0, 3] += .005
            np.testing.assert_allclose(pose_matrix(after[name]), expected, atol=1e-12)

    def test_first_pick_height_uses_actual_endpoint_feedback(self):
        reference = first_pick_height_reference(
            self.source, self.loading, require_measured=True)
        state = deepcopy(self.state)
        measured = read(self.source / "loading/pick_execution/execution.json"
                        )["settled_feedback"]["positions"]
        js = state["joint_state"]
        js["position"] = [measured.get(n, q) for n, q in zip(js["name"], js["position"])]
        wrist = make_fk(ROOT / self.loading["model"], "right")(state)
        height = float((wrist[:3, 3]+wrist[:3, :3] @ self.offset)[2])
        self.assertTrue(reference["measured_joint_feedback"])
        self.assertAlmostEqual(reference["tool_reference_z_m"], height, places=12)
        output = pose_matrix(self.targets(height=height)["output_place"])
        self.assertAlmostEqual((output[:3, 3]+output[:3, :3] @ self.offset)[2],
                               height, places=12)
        # Different wrist headings require a Z conversion, not copying wrist Z.
        self.assertGreater(abs(output[2, 3]-wrist[2, 3]), .001)

    def test_runtime_height_updates_output_approach_and_rise_only(self):
        before, after = self.targets(height=.808), self.targets(height=.810)
        for name in before:
            expected = pose_matrix(before[name])
            if name in ("output_place", "output_place_above"):
                expected[2, 3] += .002
            np.testing.assert_allclose(pose_matrix(after[name]), expected, atol=1e-12)

    def test_continuation_chain_finds_original_first_pick(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp)
            save(source / "workflow.json", dict(continuation_source=str(self.source)))
            reference = first_pick_height_reference(source, self.loading, require_measured=True)
        self.assertEqual(Path(reference["loading_run"]), self.source / "loading")

    def test_missing_measured_pick_is_not_replaced_by_preview_during_execution(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp)
            (source / "pick_plan").mkdir()
            save(source / "pick_plan/endpoint_state.json", self.state)
            preview = first_pick_height_reference(source, self.loading)
            self.assertFalse(preview["measured_joint_feedback"])
            with self.assertRaisesRegex(ValueError, "requires completed first-pick"):
                first_pick_height_reference(source, self.loading, require_measured=True)

    def test_preview_uses_table_reference_and_rejects_nonfinite_height_or_policy(self):
        output = pose_matrix(self.targets()["output_place"])
        self.assertAlmostEqual((output[:3, 3]+output[:3, :3] @ self.offset)[2],
                               self.loading["plane_z_m"], places=12)
        for value in (float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                self.targets(height=value)
        with self.assertRaisesRegex(ValueError, "height source"):
            validate_cycle_config(self.cycle | {"output_height_source": "unknown"})

    def test_every_cycle_planner_scale_and_default_is_one(self):
        self.assertEqual(self.cycle["velocity_scale"], 1.)
        self.assertEqual(self.cycle["acceleration_scale"], 1.)
        parameters = inspect.signature(CyclePlanner).parameters
        self.assertEqual(parameters["velocity_scale"].default, 1.)
        self.assertEqual(parameters["acceleration_scale"].default, 1.)
