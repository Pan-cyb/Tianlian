"""Chain validated rest-to-rest paths without inserting a timed dwell."""

from copy import deepcopy
import numpy as np

from execute_y2m_checked_hover import slow_trajectory, trajectory_arm


def endpoint_state(start, trajectory):
    trajectory = slow_trajectory(trajectory, 1., arm=trajectory_arm(trajectory))
    result = deepcopy(start)
    joints = result["joint_state"]
    positions = dict(zip(joints["name"], joints["position"]))
    positions.update(zip(trajectory["joint_trajectory"]["joint_names"],
                         trajectory["joint_trajectory"]["points"][-1]["positions"]))
    joints["position"] = [positions[name] for name in joints["name"]]
    joints["velocity"], joints["effort"] = [], []
    return result


def chain_trajectories(first, second):
    arm = trajectory_arm(first)
    if trajectory_arm(second) != arm:
        raise ValueError("Chained trajectories use different arms")
    first, second = slow_trajectory(first, 1., arm=arm), slow_trajectory(second, 1., arm=arm)
    left, right = first["joint_trajectory"], second["joint_trajectory"]
    if left["joint_names"] != right["joint_names"]:
        raise ValueError("Chained trajectories have different joints")
    if np.max(np.abs(np.array(left["points"][-1]["positions"]) -
                     right["points"][0]["positions"])) > 1e-6:
        raise ValueError("Chained trajectories do not share an endpoint")
    for trajectory in (first, second):
        if trajectory.get("multi_dof_joint_trajectory", {}).get("points"):
            raise ValueError("Only right-arm joint trajectories can be chained")
    final = left["points"][-1]["time_from_start"]
    offset_ns = final["sec"] * 10**9 + final["nanosec"]
    # The shared zero-velocity knot remains, but no extra time is added there.
    # Stop at the corner with zero acceleration instead of carrying the prior
    # segment's terminal braking acceleration into the next segment.
    left["points"][-1]["accelerations"] = [0.] * len(left["joint_names"])
    for point in right["points"][1:]:
        stamp = point["time_from_start"]
        ns = offset_ns + stamp["sec"] * 10**9 + stamp["nanosec"]
        stamp["sec"], stamp["nanosec"] = divmod(ns, 10**9)
        left["points"].append(point)
    return first
