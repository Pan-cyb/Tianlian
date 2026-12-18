"""Validated contact entry and empty-gripper return; never retry physical motion."""

import copy
from contextlib import contextmanager

import numpy as np

from .configuration import read_json
from .task_geometry import return_waypoints


def snapshot(runtime, path, target, name):
    motion = runtime.motion
    return dict(name=name, trajectory=copy.deepcopy(path), target=np.array(target),
                scale=motion.trajectory_scales.get(id(path), 1.0),
                geometry=copy.deepcopy(motion.cartesian_plan_geometry.get(id(path))),
                optimization=copy.deepcopy(getattr(motion, "optimization_records", {}).get(id(path))))


def restore(runtime, record):
    path = copy.deepcopy(record["trajectory"])
    runtime.motion.trajectory_scales[id(path)] = record["scale"]
    if record["geometry"] is not None:
        runtime.motion.cartesian_plan_geometry[id(path)] = copy.deepcopy(record["geometry"])
    if record.get("optimization"):
        runtime.motion.optimization_records = getattr(runtime.motion, "optimization_records", {})
        runtime.motion.optimization_records[id(path)] = copy.deepcopy(record["optimization"])
    return path


def contact_trace_valid(depths, entry, tolerance_mm=0.5):
    """A contact is confined to one endpoint and never deeper than at that endpoint."""
    depths = list(depths)
    if not depths or not all(np.isfinite(v) and v >= 0 for v in depths):
        return False
    indices = [i for i, value in enumerate(depths) if value > 0]
    if not indices:
        return True
    expected = (list(range(indices[0], len(depths))) if entry else
                list(range(indices[-1] + 1)))
    endpoint = depths[-1] if entry else depths[0]
    return indices == expected and max(depths) <= endpoint + tolerance_mm


def audit_contacts(runtime, paths, profile, entry, role=None):
    """Query ordinary ACM at interpolated samples, outside the contact permission.

    Intentional overlap of the conservative tool box with the grasped part is
    permitted only at entry/exit. Fixture, other links and re-entry stay forbidden.
    """
    from moveit_msgs.srv import GetStateValidity

    role = ("source" if entry else "placed") if role is None else role
    allowed = {frozenset([runtime.ids(profile)[role], link])
               for link in runtime.spec["touch_links"]}
    # Returning from a seated part may initially touch the fixture with the tool.
    if not entry and role == "placed":
        allowed |= {frozenset([runtime.ids(profile)["fixture"], link])
                    for link in runtime.spec["fixture_contact_links"]}
    baseline = runtime.motion.state()
    traces = {}
    count = 0
    for path in paths:
        points = np.asarray([p.positions for p in path.points], float)
        if len(points) < 2 or not np.isfinite(points).all():
            raise ValueError("invalid shortcut trajectory samples")
        samples = [points[0]]
        for left, right in zip(points, points[1:]):
            steps = max(1, int(np.ceil(np.max(np.abs(right - left)) / 0.02)))
            samples.extend(left + (right - left) * i / steps for i in range(1, steps + 1))
        for qpoint in samples:
            runtime.runner.check_cancel()
            state = copy.deepcopy(baseline)
            q = dict(zip(state.joint_state.name, state.joint_state.position))
            q.update(zip(path.joint_names, map(float, qpoint)))
            state.joint_state.name, state.joint_state.position = list(q), list(q.values())
            request = GetStateValidity.Request(robot_state=state, group_name=runtime.motion.group_name)
            response = runtime.motion.wait(runtime.motion.valid_client.call_async(request), 3)
            if not response.valid and not response.contacts:
                raise ValueError("shortcut state invalid without contact details")
            for values in traces.values():
                values.append(0.0)
            for contact in response.contacts:
                pair = frozenset([contact.contact_body_1, contact.contact_body_2])
                if pair not in allowed:
                    raise ValueError("shortcut has unapproved collision: " + str(sorted(pair)))
                depth = max(float(contact.depth) * 1000, 1e-9)
                if not np.isfinite(depth):
                    raise ValueError("nonfinite shortcut contact depth")
                values = traces.setdefault(pair, [0.0] * (count + 1))
                values[-1] = max(values[-1], depth)
            count += 1
    for pair, values in traces.items():
        if not contact_trace_valid(values, entry):
            raise ValueError("shortcut contact deepens or re-enters: " + str(sorted(pair)))
    return dict(samples=count, endpoint_contacts=[sorted(pair) for pair in traces])


def plan_entry(runtime, profile, target, planner):
    with runtime.contacts("source_tool", profile):
        path = planner()
    audit_contacts(runtime, [path], profile, entry=True)
    return path


@contextmanager
def virtual_joints(runtime):
    """Nested virtual joints only: no scene edits, no movement, restore on all exits."""
    from moveit_msgs.srv import GetPositionFK
    from k1_motion.planning_scene import pose_matrix

    motion = runtime.motion
    original_state, original_current = motion.state, motion.current
    original_only = getattr(motion, "planning_only", False)
    state = copy.deepcopy(original_state())

    def current(frame=None):
        request = GetPositionFK.Request()
        request.header.frame_id = runtime.base_frame
        request.fk_link_names = [frame or runtime.spec["tool_link"]]
        request.robot_state = state
        response = motion.wait(motion.fk_client.call_async(request), 5)
        if response.error_code.val != 1:
            raise ValueError("shortcut virtual FK failed")
        return pose_matrix(response.pose_stamped[0].pose)

    def advance(path):
        q = dict(zip(state.joint_state.name, state.joint_state.position))
        q.update(zip(path.joint_names, path.points[-1].positions))
        state.joint_state.name, state.joint_state.position = list(q), list(q.values())

    motion.state, motion.current, motion.planning_only = lambda: copy.deepcopy(state), current, True
    try:
        yield advance
    finally:
        motion.state, motion.current, motion.planning_only = original_state, original_current, original_only


def plan_return(runtime, profile, prefix, route=None, candidate=None):
    cache = getattr(runtime, "pick_return_cache", None)
    cached = cache.load() if cache is not None else None
    if cached is not None:
        try:
            return _plan_return(runtime, profile, prefix, candidate=cached)
        except ValueError as error:
            cache.invalidate("return", error)
            # Never recycle the rejected disk route through another cache.
            route, candidate = None, None
    if candidate is not None and cache is not None and cache.enabled():
        try:
            return _plan_return(runtime, profile, prefix, candidate=candidate)
        except ValueError as error:
            cache.invalidate("return", error)
            route, candidate = None, None
    return _plan_return(runtime, profile, prefix, route=route, candidate=candidate)


def plan_output_return(runtime, profile, prefix="return_home_"):
    return _plan_return(runtime, profile, prefix, route=runtime.motion_route(),
                        contact_mode="output_tool", contact_role="output")


def _plan_return(runtime, profile, prefix, route=None, candidate=None,
                 contact_mode="placed_tool", contact_role="placed"):
    data = read_json(runtime.configuration.data_path(runtime.spec["home_file"]))
    home = data.get("joints_rad") or dict(zip(data["joint_names"], data["points"][0]["positions"]))
    records = []
    with virtual_joints(runtime) as advance:
        with runtime.contacts(contact_mode, profile):
            if candidate is not None:
                for record in candidate:
                    path = restore(runtime, record)
                    runtime.motion.verify_general_path(path, record["target"])
                    records.append(snapshot(runtime, path, record["target"], record["name"]))
                    advance(path)
            else:
                for i, waypoint in enumerate(return_waypoints(runtime.joints(), home)):
                    name = prefix + str(i)
                    def planner():
                        cache = getattr(runtime, "pick_return_cache", None)
                        if cache is not None:
                            cache.planning(name)
                        return runtime.motion.plan_joint_goal(waypoint)
                    if route is None:
                        path, target = planner()
                    else:
                        path, target = route.joint(name, waypoint, planner)
                    records.append(snapshot(runtime, path, target, name))
                    advance(path)
            if max(abs(runtime.joints()[n] - v) for n, v in home.items()) > 0.005:
                raise ValueError("shortcut does not end at taught home joints")
        # Do not let the scoped placed/tool permission hide a collision during return.
        audit_contacts(runtime, [record["trajectory"] for record in records], profile, entry=False,
                       role=contact_role)
    return records
