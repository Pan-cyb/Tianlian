"""Persist only descent and final return after a successful pick_place suffix."""
import math
import shutil
import time
from pathlib import Path

import numpy as np

from .checkpoint_runner import atomic_json
from .configuration import digest, read_json

PICK_CACHE_POSITION_TOLERANCE_MM = 5.0
PICK_CACHE_ORIENTATION_TOLERANCE_DEG = 25.0


class PickReturnCacheInvalid(RuntimeError):
    code = "PICK_RETURN_CACHE_INVALID"


class PickReturnCache:
    def __init__(self, runtime):
        self.runtime = runtime
        self.pending_descent = None
        self.invalidated = set()

    def reset(self):
        self.pending_descent = None
        self.invalidated.clear()

    def invalidate(self, stage, reason):
        path = str(self.path())
        self.invalidated.add(path)
        state = self.runtime.runner.state.setdefault("pick_return_cache", {})
        state.setdefault("fallbacks", []).append(dict(stage=stage, reason=str(reason), path=path))
        state["reused_stages"] = [name for name in state.get("reused_stages", []) if name != stage]
        self.status(source="planning_fallback", stored_after_success=False)

    def enabled(self):
        runner = self.runtime.runner
        return (self.runtime.side == "left" and runner is not None
                and runner.report.get("command") == "pick_place")

    def context(self):
        rt = self.runtime
        home = read_json(rt.configuration.data_path(rt.spec["home_file"]))
        return dict(schema=2, side=rt.side, profile=rt.profile,
                    configuration=rt.configuration.fingerprint, home=home)

    def path(self):
        return Path(self.runtime.configuration.data_path("runtime/pick_return_cache")) / (digest(self.context()) + ".json")

    def status(self, **values):
        values.update(position_tolerance_mm=PICK_CACHE_POSITION_TOLERANCE_MM,
                      orientation_tolerance_deg=PICK_CACHE_ORIENTATION_TOLERANCE_DEG)
        return self.runtime.runner.state.setdefault("pick_return_cache", {}).update(values)

    def load(self, stage="return"):
        if not self.enabled():
            return None
        path = self.path()
        if not path.exists() or str(path) in self.invalidated:
            self.status(source="planning_fallback" if str(path) in self.invalidated else "none",
                        persistent=True, path=str(path), stored_after_success=False)
            return None
        try:
            from rosidl_runtime_py.set_message import set_message_fields
            from trajectory_msgs.msg import JointTrajectory
            data = read_json(path)
            if data["key"] != digest(self.context()) or data["schema"] != 2 or not data["records"]:
                raise ValueError("cache identity/schema/records invalid")
            items = data["records"] if stage == "return" else [data["descent"]]
            records = []
            for item in items:
                trajectory = JointTrajectory()
                set_message_fields(trajectory, item["trajectory"])
                target = np.asarray(item["target"], float)
                scale = float(item["scale"])
                if target.shape != (4, 4) or not np.isfinite(target).all() or not math.isfinite(scale) or scale <= 0:
                    raise ValueError("cache target/planning scale invalid")
                geometry = item["geometry"]
                if geometry is not None:
                    geometry = (np.array(geometry[0], float), np.array(geometry[1], float), geometry[2])
                records.append(dict(name=item["name"], trajectory=trajectory, target=target,
                                    scale=scale, geometry=geometry, optimization=item.get("optimization")))
        except Exception as error:
            self.invalidate(stage, f"cannot read cached trajectory: {error}")
            return None
        self.status(source="successful_execution_disk", persistent=True, path=str(path),
                    stored_after_success=True)
        status = self.runtime.runner.state["pick_return_cache"]
        status.setdefault("planning_calls", [])
        status.setdefault("reused_stages", []).append(stage)
        return records

    def descent(self, target, planner, validator=None):
        if not self.enabled():
            return planner()
        from .finish_cache import same_pose
        from .pick_shortcuts import restore
        records = self.load("release")
        if records is None:
            self.planning("release")
            return planner()
        try:
            record = records[0]
            if not same_pose(record["target"], target, PICK_CACHE_POSITION_TOLERANCE_MM,
                             PICK_CACHE_ORIENTATION_TOLERANCE_DEG):
                raise ValueError("cached descent target changed")
            trajectory = restore(self.runtime, record)
            self.runtime.motion.verify_general_path(trajectory, target)
            if validator is not None:
                validator(trajectory)
            return trajectory
        except ValueError as error:
            self.invalidate("release", error)
        # Only validation failures fall back. A fresh planner failure propagates;
        # no physical execute() call is inside this retry boundary.
        self.planning("release")
        return planner()

    def record_descent(self, trajectory, target):
        if self.enabled() and self.runtime.runner.report.get("execute") and not getattr(self.runtime.motion, "planning_only", False):
            from .pick_shortcuts import snapshot
            self.pending_descent = snapshot(self.runtime, trajectory, target, "release")

    def planning(self, name):
        if self.enabled():
            self.runtime.runner.state.setdefault("pick_return_cache", {}).setdefault("planning_calls", []).append(name)

    def store(self, records):
        rt = self.runtime
        if not self.enabled() or not rt.runner.report.get("execute") or getattr(rt.motion, "planning_only", False):
            return
        if self.pending_descent is None:
            # A resumed return alone cannot prove that a new descent succeeded.
            self.status(stored_after_success=False, store_skipped="no verified descent in this task")
            return
        # Persist only after actual endpoint/OPEN checks have succeeded, never after a preview.
        from rosidl_runtime_py.convert import message_to_ordereddict
        context = self.context()
        data = context["home"]
        home = data.get("joints_rad") or dict(zip(data["joint_names"], data["points"][0]["positions"]))
        actual = rt.joints()
        if not records or any(not math.isfinite(actual[n]) or abs(actual[n] - value) > .005 for n, value in home.items()):
            raise PickReturnCacheInvalid("final return endpoint not verified; cache not saved")
        def encode(item):
            geometry = item["geometry"]
            if geometry is not None:
                geometry = [np.asarray(geometry[0]).tolist(), np.asarray(geometry[1]).tolist(), geometry[2]]
            return dict(name=item["name"], trajectory=message_to_ordereddict(item["trajectory"]),
                        target=np.asarray(item["target"]).tolist(), scale=item["scale"], geometry=geometry, optimization=item.get("optimization"))
        encoded = [encode(item) for item in records]
        path = self.path()
        # Keep the previous file until a complete fresh physical suffix succeeds.
        # Preserve a copy before atomically replacing an invalidated entry.
        if not path.exists() or str(path) in self.invalidated:
            if path.exists():
                shutil.copy2(path, path.with_name(path.name + f".replaced.{time.time_ns()}.bak"))
            atomic_json(path, dict(schema=2, key=digest(context), records=encoded,
                                   descent=encode(self.pending_descent)))
            self.invalidated.discard(str(path))
        self.status(persistent=True, path=str(path), stored_after_success=True)
