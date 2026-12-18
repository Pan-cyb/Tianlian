"""Left-only preflight reuse and speculative transfer from a lift endpoint.

The worker owns its state methods/config/metadata. It never changes the shared
scene or contact matrix. Its candidate is rechecked under the ordinary scene
after lift contact permissions have been restored, before physical execution.
"""

import copy
from concurrent.futures import ThreadPoolExecutor
import threading
import time

import numpy as np

from .finish_cache import same_pose
from .pick_shortcuts import snapshot, restore


def key(name):
    return name.replace("regrasp_final_return_", "final_return_").replace("return_home_", "final_return_")


def follows(record, lift, target):
    if record is None or not same_pose(record["target"], target):
        return False
    first = dict(zip(record["trajectory"].joint_names, record["trajectory"].points[0].positions))
    end = dict(zip(lift.joint_names, lift.points[-1].positions))
    return set(first) == set(end) and all(abs(first[n] - end[n]) <= .005 for n in first)


class LeftPlans:
    def __init__(self, runtime):
        self.runtime = runtime
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="left_transfer_plan")
        self.records = {}
        self.pending = None
        self.pending_joint = None
        self.offered = None
        self.stop = threading.Event()

    def reset(self):
        self.stop.set()
        if self.pending:
            self.pending[2].cancel()
        if self.pending_joint:
            self.pending_joint[2].cancel()
        self.pending_joint = None
        self.pending = None
        self.offered = None
        self.records.clear()
        self.stop = threading.Event()

    def commit(self, records):
        self.records = {key(name): copy.deepcopy(record) for name, record in records.items()}

    def offer(self, name, target):
        self.offered = (name, np.array(target, copy=True))

    def start(self, lift):
        if self.offered is None or self.pending is not None:
            return
        name, target = self.offered
        self.offered = None
        if follows(self.records.get(name), lift, target):
            return  # An already verified preflight avoids redundant speculative work.
        runtime = self.runtime
        worker = copy.copy(runtime.motion)
        worker.cfg = copy.deepcopy(runtime.motion.cfg)
        stage = getattr(runtime, "motion_stage_limits", lambda *args: None)(getattr(runtime, "profile", None), name)
        if stage is not None:
            worker.cfg["execution"]["motion_limits"] = stage
        worker.trajectory_scales = {}
        worker.cartesian_plan_geometry = {}
        worker.planning_only = True
        state = copy.deepcopy(runtime.motion.state())
        q = dict(zip(state.joint_state.name, state.joint_state.position))
        q.update(zip(lift.joint_names, lift.points[-1].positions))
        state.joint_state.name, state.joint_state.position = list(q), list(q.values())
        worker.state = lambda: copy.deepcopy(state)
        stop = self.stop
        runner = runtime.runner

        def plan():
            from k1_motion.cancellation import bind_cancel
            with bind_cancel(lambda: stop.is_set() or runner.cancelled()):
                path = worker.plan_near_current(target)
                return dict(name=name, trajectory=copy.deepcopy(path), target=target,
                            scale=worker.trajectory_scales.get(id(path), .05), geometry=None)

        self.pending = (name, target, self.pool.submit(plan))
        runtime.runner.state.setdefault("left_planning", {}).setdefault("lookahead_started", []).append(name)

    def start_unload_return(self, retreat):
        """Plan empty-gripper home from the retreat endpoint while it is moving."""
        from .configuration import read_json
        from .task_geometry import return_waypoints
        from .regrasp_speed import pick_speed_parameters
        runtime = self.runtime
        if self.pending_joint is not None:
            return
        data = read_json(runtime.configuration.data_path(runtime.spec["home_file"]))
        home = data.get("joints_rad")
        if home is None:
            home = dict(zip(data["joint_names"], data["points"][0]["positions"]))
        end = dict(zip(retreat.joint_names, retreat.points[-1].positions))
        waypoints = return_waypoints(end, home)
        if len(waypoints) != 1:
            return  # Preserve the existing segmented return for large unwinds.
        name, waypoint = "return_home_0", waypoints[0]
        route = runtime.motion_route()
        if route is not None and name in route.cached:
            return  # A successful cached return is already available.
        worker = copy.copy(runtime.motion)
        worker.cfg = copy.deepcopy(runtime.motion.cfg)
        worker.cfg["execution"].update(pick_speed_parameters(runtime.profile, "return_home", False))
        stage = getattr(runtime, "motion_stage_limits", lambda *args: None)(getattr(runtime, "profile", None), name)
        if stage is not None:
            worker.cfg["execution"]["motion_limits"] = stage
        policy = worker.cfg["execution"].setdefault("joint_goal_planning", {})
        policy["valid_candidates"] = 1  # Keep retries for rejected paths, stop at the first valid path.
        worker.trajectory_scales = {}
        worker.cartesian_plan_geometry = {}
        worker.planning_only = True
        state = copy.deepcopy(runtime.motion.state())
        q = dict(zip(state.joint_state.name, state.joint_state.position))
        q.update(end)
        state.joint_state.name, state.joint_state.position = list(q), list(q.values())
        worker.state = lambda: copy.deepcopy(state)
        stop, runner = self.stop, runtime.runner

        def plan():
            from k1_motion.cancellation import bind_cancel
            with bind_cancel(lambda: stop.is_set() or runner.cancelled()):
                path, target = worker.plan_joint_goal(waypoint)
                return dict(name=name, trajectory=copy.deepcopy(path), target=target,
                            scale=worker.trajectory_scales.get(id(path), .05), geometry=None)

        self.pending_joint = (name, waypoint, self.pool.submit(plan))
        runner.state.setdefault("left_planning", {}).setdefault("lookahead_started", []).append(name)

    def joint(self, name, waypoint, planner):
        if self.pending_joint is not None and self.pending_joint[0] == name:
            _, expected, future = self.pending_joint
            self.pending_joint = None
            try:
                if set(expected) != set(waypoint) or any(abs(expected[n] - waypoint[n]) > .005 for n in waypoint):
                    raise ValueError("lookahead home waypoint changed")
                deadline = time.monotonic() + 25
                while not future.done():
                    self.runtime.runner.check_cancel()
                    if time.monotonic() > deadline:
                        raise TimeoutError("return lookahead planning deadline exceeded")
                    time.sleep(.02)
                record = future.result()
                path = restore(self.runtime, record)
                self.runtime.motion.verify_general_path(path, record["target"])
                self.runtime.runner.state.setdefault("left_planning", {}).setdefault("reused", []).append(
                    dict(stage=name, source="retreat_lookahead"))
                return path, record["target"].copy()
            except (ValueError, TimeoutError) as error:
                self.reject(name, error)
        record = self.records.get(key(name))
        if record is not None:
            path = record["trajectory"]
            end = dict(zip(path.joint_names, path.points[-1].positions))
            if set(end) == set(waypoint) and all(abs(end[n] - v) <= .005 for n, v in waypoint.items()):
                result = self.take(name, record["target"])
                if result is not None:
                    return result, record["target"].copy()
        return planner()

    def take(self, name, target, validator=None):
        name = key(name)
        runtime = self.runtime
        record = self.records.pop(name, None)
        source = "preflight"
        if record is None and self.pending and self.pending[0] == name:
            _, expected, future = self.pending
            self.pending = None
            source = "lift_lookahead"
            if same_pose(expected, target):
                deadline = time.monotonic() + 25
                try:
                    while not future.done():
                        runtime.runner.check_cancel()
                        if time.monotonic() > deadline:
                            raise ValueError("lookahead planning deadline exceeded")
                        time.sleep(.02)
                    record = future.result()
                except (ValueError, TimeoutError) as error:
                    self.reject(name, error)
        if record is None:
            return None
        try:
            if not same_pose(record["target"], target):
                raise ValueError("preflight target changed")
            path = restore(runtime, record)
            # Live start joints, attached payload and current collision matrix:
            # no contact permissions are added here to rescue a speculative path.
            runtime.motion.verify_general_path(path, target)
            if validator:
                validator(path)
        except ValueError as error:
            self.reject(name, error)
            if self.pending and self.pending[0] == name:
                return self.take(name, target, validator)
            return None
        runtime.runner.state.setdefault("left_planning", {}).setdefault("reused", []).append(
            dict(stage=name, source=source))
        return path

    def reject(self, name, reason):
        self.runtime.runner.state.setdefault("left_planning", {}).setdefault("fallbacks", []).append(
            dict(stage=name, reason=str(reason)))


def remember(runtime, records, name, path, target):
    if getattr(runtime, "left_plans", None) is not None:
        records[name] = snapshot(runtime, path, target, name)
