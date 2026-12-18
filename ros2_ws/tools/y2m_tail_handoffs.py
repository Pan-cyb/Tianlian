"""Join checked tail motions without crossing jaw or arm handoffs."""

from copy import deepcopy
import hashlib
import math

from run_y2m_loading import read, save
from y2m_trajectory_chain import chain_trajectories, endpoint_state
from execute_y2m_checked_hover import slow_trajectory, validate_no_motion_path


GROUPS = (
    ("left_process", ("left_above", "left_descend", "left_rise", "left_return")),
    ("unload_approach", ("unload_above", "unload_descend")),
    ("unload_transfer", ("unload_lift", "output_above", "output_descend")),
    ("unload_retreat", ("output_rise", "right_return")),
)


def jaw_state(step):
    return step.get("jaw_state", "holding" if step["name"] in (
        "unload_lift", "output_above", "output_descend") else "open")


def execution_steps(steps):
    """Only combine the exact contiguous, single-arm groups reviewed here."""
    result = []
    index = 0
    while index < len(steps):
        for name, members in GROUPS:
            selected = steps[index:index+len(members)]
            if tuple(s["name"] for s in selected) != members:
                continue
            if (any(s["kind"] != "motion" for s in selected)
                    or len({s["arm"] for s in selected}) != 1
                    or len({jaw_state(s) for s in selected}) != 1):
                raise ValueError(f"Group crosses an arm or jaw handoff: {name}")
            result.append(dict(
                name=name, kind="motion", arm=selected[0]["arm"],
                jaw_state=jaw_state(selected[0]), source_stages=list(members),
                completion_stage=members[-1]))
            index += len(members)
            break
        else:
            result.append(deepcopy(steps[index]))
            index += 1
    return result


def positions(state):
    js = state["joint_state"]
    if len(js["name"]) != len(js["position"]) or len(set(js["name"])) != len(js["name"]):
        raise ValueError("Invalid saved full joint state")
    result = dict(zip(js["name"], js["position"]))
    if not all(math.isfinite(q) for q in result.values()):
        raise ValueError("Nonfinite saved joint state")
    return result


def same_state(actual, expected):
    actual, expected = positions(actual), positions(expected)
    if (actual.keys() != expected.keys()
            or any(abs(actual[n]-q) > 1e-6 for n, q in expected.items())):
        raise ValueError("Joined plans do not share a full-state handoff")


def combine_group(root, step):
    """Keep source evidence, timing and knots; validate again before dispatch."""
    arm = step["arm"]
    reports, sources, junctions = [], [], []
    combined = start = previous = None
    for name in step["source_stages"]:
        directory = root / (name+"_plan")
        report = read(directory / "report.json")
        if (report.get("plan_code") != 1 or report.get("endpoint_valid") is not True
                or report.get("error") or report.get("arm") != arm):
            raise ValueError(f"Source plan did not pass: {name}")
        model = report.get("model_sha256")
        if not model or (reports and model != reports[0]["model_sha256"]):
            raise ValueError("Joined plans must use the same checked model")
        source = directory / "trajectory.json"
        trajectory = slow_trajectory(read(source), 1., arm=arm)
        state = read(directory / "start_state.json")
        current = positions(state)
        tr = trajectory["joint_trajectory"]
        if any(n not in current or abs(current[n]-q) > 1e-6
               for n, q in zip(tr["joint_names"], tr["points"][0]["positions"])):
            raise ValueError(f"Source trajectory differs from its start: {name}")
        if report.get("no_motion_required"):
            validate_no_motion_path(trajectory)
        end = endpoint_state(state, trajectory)
        same_state(end, read(directory / "endpoint_state.json"))
        if combined is None:
            combined, start = trajectory, state
        else:
            same_state(state, previous)
            stamp = combined["joint_trajectory"]["points"][-1]["time_from_start"]
            junctions.append(dict(
                after_stage=step["source_stages"][len(reports)-1],
                time_from_start=deepcopy(stamp), velocity="zero", added_dwell_s=0.))
            combined = chain_trajectories(combined, trajectory)
        previous = end
        sources.append(dict(stage=name, directory=str(directory),
                            trajectory_sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
        reports.append(report)
    if combined is None:
        raise ValueError("Empty tail motion group")
    same_state(endpoint_state(start, combined), previous)
    directory = root / (step["name"]+"_plan")
    directory.mkdir(parents=True, exist_ok=False)
    save(directory / "start_state.json", start)
    save(directory / "trajectory.json", combined)
    save(directory / "endpoint_state.json", previous)
    save(directory / "report.json", dict(
        operation=step["name"], arm=arm, plan_code=1, endpoint_valid=True,
        execution_requested=False, preplanned=True,
        source_stages=step["source_stages"], sources=sources, junctions=junctions,
        model_sha256=reports[0]["model_sha256"],
        no_motion_required=all(r.get("no_motion_required", False) for r in reports),
        added_dwell_s=0., junction_velocity="zero_without_timed_dwell",
        junction_acceleration="zero_as_in_existing_loading_chain",
        full_path_recheck_required_before_execution=True,
        final_endpoint_settling_required=True))


def prepare_handoffs(root, steps, *, mode="chained"):
    if mode not in ("chained", "separate"):
        raise ValueError(f"Unknown tail action mode: {mode}")
    result = execution_steps(steps) if mode == "chained" else deepcopy(steps)
    for step in result:
        if step.get("source_stages"):
            combine_group(root, step)
    save(root / "tail_execution_steps.json", result)
    return result
