"""Process-local fixture and success-only unload trajectory reuse."""

import copy
from contextlib import contextmanager

import numpy as np

from .configuration import ConfigurationError, digest, read_json
from .finish_cache import Route, same_pose

UNLOAD_CACHE_POSITION_TOLERANCE_MM = 20.0


class UnloadRoute(Route):
    def invalidate(self, name, reason):
        super().invalidate(name, reason)
        if self.source == "successful_execution":
            raise ConfigurationError(
                "UNLOAD_CACHE_INVALID",
                f"cached unload {name} failed live validation: {reason}; "
                "stopped without replanning",
            )

    def tracked(self, name, planner):
        def call():
            if self.source == "successful_execution":
                raise ConfigurationError(
                    "UNLOAD_CACHE_INVALID", f"cached unload stage {name} missing; stopped without replanning")
            self.cache.runtime.runner.state["unload_cache"]["planning_calls"].append(name)
            return planner()
        return call

    def poses_match(self, left, right):
        return same_pose(left, right, position_tolerance_mm=UNLOAD_CACHE_POSITION_TOLERANCE_MM)

    def fastest(self, name, planner, joint=False):
        """Choose the shortest retimed duration from three verified candidates.

        All candidates use the same planning scale. Straight contact motions
        keep their Cartesian path; only free-space and home segments compete.
        """
        candidates, evaluations = [], []
        for attempt in range(3):
            self.cache.runtime.runner.check_cancel()
            try:
                result = planner()
                path = result[0] if joint else result
                stamp = path.points[-1].time_from_start
                duration = float(stamp.sec + stamp.nanosec * 1e-9)
                scale = self.cache.runtime.motion.trajectory_scales.get(id(path), 1.0)
                # Normalize different planning scales before comparing.
                cost = duration * scale
                if not np.isfinite(cost) or cost <= 0:
                    raise ValueError("invalid unload candidate duration")
                candidates.append((cost, attempt, result))
                evaluations.append(dict(attempt=attempt, normalized_duration_s=cost))
            except ValueError as error:
                evaluations.append(dict(attempt=attempt, rejected=str(error)))
        if not candidates:
            raise ValueError("no verified unload candidate: " + str(evaluations))
        _, chosen, result = min(candidates, key=lambda item: item[:2])
        self.candidates[name] = dict(chosen=chosen, evaluations=evaluations)
        return result

    def plan(self, name, target, planner, validator=None):
        planner = self.tracked(name, planner)
        if self.source != "successful_execution" and name in {"unload_approach", "unload_transfer"}:
            original = planner
            def planner():
                return self.fastest(name, original)
        return super().plan(name, target, planner, validator)

    def joint(self, name, waypoint, planner):
        # plan_joint_goal already searches multiple candidates. Do not repeat that
        # entire search three times when the cache is cold.
        return super().joint(name, waypoint, self.tracked(name, planner))


class UnloadTrajectoryCache:
    def __init__(self, runtime):
        self.runtime = runtime
        self.entries = {}
        self.fixtures = {}
        self.active = None
        self.preflight = None  # Route invalidation also supports finish preflight.

    def profile_key(self, profile):
        return digest(dict(profile=profile, station=self.runtime.configuration.fingerprint))

    def remember_placement(self, profile, fixture, body):
        # Associate the observation with the body actually detached into the fixture.
        self.fixtures[profile["id"]] = dict(
            key=self.profile_key(profile), fixture=copy.deepcopy(fixture), body=np.array(body))

    def fixture(self, profile, manually_loaded):
        entry = self.fixtures.get(profile["id"])
        if not manually_loaded and entry and entry["key"] == self.profile_key(profile):
            body = self.runtime.placed_body(profile)
            if same_pose(body, entry["body"], position_tolerance_mm=UNLOAD_CACHE_POSITION_TOLERANCE_MM):
                return copy.deepcopy(entry["fixture"]), "pick_place"
        fresh = self.runtime.observe("fixture", profile)
        # Manual repeated unloads have no pick/place provenance. Re-observe to
        # detect movement, but retain the successful fixed pose within measured
        # the accepted positional tolerance instead of accumulating camera jitter.
        entry = self.entries.get(self.route_key(profile))
        if manually_loaded and entry and "fixture" in entry:
            previous = entry["fixture"]
            drift = float(np.linalg.norm(np.asarray(fresh["position_base_mm"]) -
                                         previous["position_base_mm"]))
            yaw = abs((fresh.get("yaw_base_deg", 0) - previous.get("yaw_base_deg", 0) + 180) % 360 - 180)
            self.runtime.runner.state["unload_fixture_match"] = dict(
                center_drift_mm=drift, yaw_drift_deg=yaw,
                maximum_center_drift_mm=UNLOAD_CACHE_POSITION_TOLERANCE_MM, maximum_yaw_drift_deg=.25,
                fresh_observation=copy.deepcopy(fresh))
            if drift <= UNLOAD_CACHE_POSITION_TOLERANCE_MM and yaw <= .25:
                return copy.deepcopy(previous), "verified_unload_anchor"
        return fresh, "fresh_observation"

    def route_key(self, profile):
        runtime = self.runtime
        return digest(dict(profile=self.profile_key(profile), side=runtime.side,
                           return_policy="direct_after_open_v1",
                           home=read_json(runtime.configuration.data_path(runtime.spec["home_file"]))))

    def begin(self, profile, state):
        key = self.route_key(profile)
        targets = {name: target for name, target in state["unload_targets"].items() if name != "unload_retreat"}
        entry = self.entries.get(key)
        cached = None
        if entry and same_pose(entry["body"], state["unload_source_body"], position_tolerance_mm=UNLOAD_CACHE_POSITION_TOLERANCE_MM) and all(
            name in entry["route"] and same_pose(entry["route"][name]["target"], target, position_tolerance_mm=UNLOAD_CACHE_POSITION_TOLERANCE_MM)
            for name, target in targets.items()
        ):
            cached = entry["route"]
        route = UnloadRoute(self, key, state["unload_fixture"]["position_base_mm"][:2], cached,
                            "successful_execution" if cached else "none")
        route.candidates = {}
        self.active = route
        state["unload_cache"] = dict(source=route.source, persistent=False,
                                     planning_calls=[],
                                     reused_stages=[], fallbacks=[], stored_after_success=False,
                                     position_tolerance_mm=UNLOAD_CACHE_POSITION_TOLERANCE_MM, orientation_tolerance_deg=.25,
                                     miss_reason=(None if cached else
                                         "body/targets exceeded pose tolerance" if entry else
                                         "no successful route in current left-arm process"))
        return route

    def record(self, trajectory, target, name):
        if self.active is not None:
            self.active.executed[name] = self.active.snapshot(trajectory, target)

    @contextmanager
    def execution(self):
        self.active = None
        try:
            yield
            route = self.active
            if route is not None:
                runner = self.runtime.runner
                required = {"unload_approach", "unload_grasp", "unload_lift",
                            "unload_transfer", "unload_release"}
                if (runner.report["execute"] and required <= route.executed.keys()
                        and any(name.startswith("return_home_") for name in route.executed)):
                    if route.source != "successful_execution":
                        self.entries[route.key] = dict(
                            fixture=copy.deepcopy(runner.state["unload_fixture"]),
                            body=copy.deepcopy(runner.state["unload_source_body"]),
                            route=copy.deepcopy(route.executed))
                    while len(self.entries) > 4:
                        self.entries.pop(next(iter(self.entries)))
                    runner.state["unload_cache"]["stored_after_success"] = True
        except BaseException:
            if self.active is not None:
                self.entries.pop(self.active.key, None)
            raise
        finally:
            route = self.active
            if route is not None:
                self.runtime.runner.state["unload_cache"].update(
                    reused_stages=list(route.reused), fallbacks=list(route.fallbacks),
                    candidate_selection=route.candidates)
                self.runtime.runner.flush()
            self.active = None
