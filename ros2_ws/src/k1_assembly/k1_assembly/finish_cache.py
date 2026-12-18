"""Reuse the verified vertical suffix of a staged pick/place, per arm process.

Only successful physical executions populate the cache. Every reuse is checked
against the current joint branch, target and collision scene; gripper/contact and
payload checks remain in the workflow. Approach is a freshly planned connector
to the cached physical joints, never an unchecked jump to an old trajectory.
"""

import copy
from contextlib import contextmanager

import numpy as np
from scipy.spatial.transform import Rotation

from .configuration import digest, read_json


def same_pose(left, right, position_tolerance_mm=0.5, orientation_tolerance_deg=0.25):
    left, right = np.asarray(left), np.asarray(right)
    return (np.linalg.norm(left[:3, 3] - right[:3, 3]) <= position_tolerance_mm and
            np.degrees(Rotation.from_matrix(left[:3, :3].T @ right[:3, :3]).magnitude()) <= orientation_tolerance_deg + 1e-9)


def stage_name(name):
    return name.replace("regrasp_final_return_", "final_return_")


class Route:
    def __init__(self, cache, key, fixture_xy, cached=None, source="none"):
        self.cache = cache
        self.key = key
        self.fixture_xy = list(fixture_xy)
        self.cached = copy.deepcopy(cached or {})
        self.source = source
        self.planned = {}
        self.executed = {}
        self.reused = []
        self.fallbacks = []

    def snapshot(self, trajectory, target):
        motion = self.cache.runtime.motion
        return dict(trajectory=copy.deepcopy(trajectory), target=np.array(target, copy=True),
                    scale=motion.trajectory_scales.get(id(trajectory), 1.0),
                    geometry=copy.deepcopy(motion.cartesian_plan_geometry.get(id(trajectory))),
                optimization=copy.deepcopy(getattr(motion, "optimization_records", {}).get(id(trajectory))))

    def restore(self, record):
        motion = self.cache.runtime.motion
        trajectory = copy.deepcopy(record["trajectory"])
        motion.trajectory_scales[id(trajectory)] = record["scale"]
        if record["geometry"] is not None:
            motion.cartesian_plan_geometry[id(trajectory)] = copy.deepcopy(record["geometry"])
        if record.get("optimization"):
            motion.optimization_records = getattr(motion, "optimization_records", {})
            motion.optimization_records[id(trajectory)] = copy.deepcopy(record["optimization"])
        return trajectory

    def invalidate(self, name, reason):
        self.fallbacks.append(dict(stage=name, reason=str(reason)))
        self.cached.clear()
        self.cache.entries.pop(self.key, None)
        if self.cache.preflight is not None and self.cache.preflight.key == self.key:
            self.cache.preflight = None

    def poses_match(self, left, right):
        return same_pose(left, right)

    def plan(self, name, target, planner, validator=None):
        name = stage_name(name)
        record = self.cached.get(name)
        validated = False
        if record is not None:
            try:
                if not self.poses_match(record["target"], target):
                    raise ValueError("cached target changed beyond allowed pose tolerance")
                trajectory = self.restore(record)
                self.cache.runtime.motion.verify_general_path(trajectory, target)
                if validator is not None:
                    validator(trajectory)
                    validated = True
                self.reused.append(name)
            except ValueError as error:
                self.invalidate(name, error)
                trajectory = planner()
        else:
            trajectory = planner()
        if validator is not None and not validated:
            validator(trajectory)
        self.planned[name] = self.snapshot(trajectory, target)
        return trajectory

    def approach(self, target, planner, direct=False):
        record = self.cached.get("lift" if direct else "grasp")
        if record is not None:
            try:
                motion = self.cache.runtime.motion
                trajectory = record["trajectory"]
                start = dict(zip(trajectory.joint_names, trajectory.points[0].positions))
                connector, _ = motion.plan_joint_goal(start)
                motion.verify_general_path(connector, target)
                self.planned["approach"] = self.snapshot(connector, target)
                return connector
            except ValueError as error:
                self.invalidate("approach", error)
        return self.plan("approach", target, planner)

    def joint(self, name, waypoint, planner):
        name = stage_name(name)
        record = self.cached.get(name)
        if record is not None:
            end = dict(zip(record["trajectory"].joint_names,
                           record["trajectory"].points[-1].positions))
            if set(end) == set(waypoint) and all(abs(end[n] - v) <= 0.005 for n, v in waypoint.items()):
                target = record["target"]
                trajectory = self.plan(name, target, lambda: planner()[0])
                return trajectory, target.copy()
            self.invalidate(name, "home waypoint changed")
        trajectory, target = planner()
        self.planned[name] = self.snapshot(trajectory, target)
        return trajectory, target


class FinishTrajectoryCache:
    def __init__(self, runtime):
        self.runtime = runtime
        self.entries = {}
        self.pending = None
        self.active = None
        self.preflight = None

    def route(self, profile, fixture, yaw):
        runtime = self.runtime
        key = digest(dict(profile=profile, station=runtime.configuration.fingerprint,
                          side=runtime.side, yaw=float(yaw) % 360,
                          home=read_json(runtime.configuration.data_path(runtime.spec["home_file"])),
                          envelope=runtime.runner.state.get("regrasp_collision_envelope")))
        xy = fixture["position_base_mm"][:2]
        entry = self.entries.get(key)
        cached = None
        source = "none"
        if entry and np.linalg.norm(np.asarray(xy) - entry["fixture_xy"]) <= 0.5:
            cached = entry["route"]
            source = "successful_execution"
        elif (self.preflight is not None and self.preflight.key == key and
              np.linalg.norm(np.asarray(xy) - self.preflight.fixture_xy) <= 0.5):
            cached = {name: record for name, record in self.preflight.planned.items() if name != "approach"}
            source = "current_cycle_preflight"
        if cached and source == "successful_execution" and runtime.runner.report.get("command") == "pick_place":
            cached = {name: record for name, record in cached.items()
                      if name == "release" or name.startswith("final_return_")}
        return Route(self, key, xy, cached, source)

    @contextmanager
    def execution(self):
        route = self.pending
        self.pending = None
        self.active = route
        if route is not None:
            # Execute the just validated full plan, including the new connector.
            route.cached = copy.deepcopy(route.planned)
            route.executed.clear()
            route.reused.clear()
        try:
            yield
            if route is not None and self.runtime.runner.report["execute"]:
                report = self.runtime.runner.state["regrasp_finish_cache"]
                report.update(execution_reused_stages=sorted(set(route.reused)),
                              fallbacks=list(route.fallbacks))
                required = {"lift", "transfer", "release"}
                shortcuts = self.runtime.runner.state.get("pick_shortcuts", {})
                if not shortcuts.get("entry_direct"):
                    required.add("grasp")
                if not shortcuts.get("return_direct"):
                    required.add("retreat")
                if required <= route.executed.keys() and any(
                    name.startswith("final_return_") for name in route.executed
                ):
                    self.entries[route.key] = dict(fixture_xy=route.fixture_xy,
                                                   route=copy.deepcopy(route.executed))
                    # One successful route per workpiece/yaw/config; discard old revisions.
                    while len(self.entries) > 4:
                        self.entries.pop(next(iter(self.entries)))
                    report["stored_after_success"] = True
                self.runtime.runner.flush()
        finally:
            self.active = None

    def record(self, trajectory, target, name):
        if self.active is not None:
            name = stage_name(name)
            if name != "approach":
                self.active.executed[name] = self.active.snapshot(trajectory, target)

    def report(self, route):
        return dict(scope="staged grasp through final return", persistent=False,
                    source=route.source,
                    reused_stages=list(route.reused), fallbacks=list(route.fallbacks),
                    stored_after_success=False)
