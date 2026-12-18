"""Compare stop-at-waypoint and Pilz blended previews; never execute."""

import argparse
from copy import deepcopy
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import time

from geometry_msgs.msg import Pose
from moveit_msgs.msg import (
    BoundingVolume, Constraints, DisplayTrajectory, MotionPlanRequest, MotionSequenceItem,
    MoveItErrorCodes, OrientationConstraint, PlanningSceneComponents, PositionConstraint, RobotState,
)
from moveit_msgs.srv import (
    GetMotionPlan, GetMotionSequence, GetPlanningScene, GetPositionFK, GetStateValidity,
)
import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile
from shape_msgs.msg import SolidPrimitive

from plan_y2m_right_boundary import Y_MIN, Z_MIN
from preview_y2m_live import MODEL, request


NS = "/y2m_compare"
FRAME, TIP, GROUP = "base_link", "right_tl_robot_link7", "right_arm"
PILZ = "pilz_industrial_motion_planner"
JOINTS = [f"right_tl_robot_joint{i}" for i in range(1, 8)]


@dataclass
class Stage:
    name: str
    pose: Pose
    planner: str
    phase: str
    blend_m: float


def xyz(pose):
    return (pose.position.x, pose.position.y, pose.position.z)


def quaternion(pose):
    return tuple(getattr(pose.orientation, k) for k in "xyzw")


def load_route(path):
    route = json.loads(path.read_text())
    if route["frame"] != FRAME or route["target_link"] != TIP or route["preview_only"] is not True:
        raise ValueError("Expected preview-only wrist poses in base_link")
    result = {}
    for operation, entries in route["operations"].items():
        if operation not in ("load", "unload"):
            raise ValueError(f"Unknown operation: {operation}")
        stages = []
        for row in entries:
            pos, quat = row["xyz_m"], row["quaternion_xyzw"]
            if pos is None or quat is None:
                raise ValueError(f"{operation}/{row['name']}: supply a verified wrist pose first")
            if (len(pos) != 3 or len(quat) != 4 or
                    not all(math.isfinite(x) for x in pos + quat) or
                    abs(math.hypot(*quat) - 1.0) > .001):
                raise ValueError(f"{row['name']}: invalid pose")
            pose = Pose()
            pose.position.x, pose.position.y, pose.position.z = pos
            pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = quat
            stages.append(Stage(row["name"], pose, row["planner"], row["phase"], row["blend_m"]))
        result[operation] = stages
    return result


def validate(start_pose, stages):
    if not stages or len({s.name for s in stages}) != len(stages):
        raise ValueError("An operation needs nonempty, uniquely named stages")
    ends = [start_pose] + [s.pose for s in stages]
    for i, stage in enumerate(stages):
        r = stage.blend_m
        if stage.planner not in ("LIN", "PTP", "OMPL") or stage.phase not in ("free", "guarded"):
            raise ValueError(f"{stage.name}: unknown planner or phase")
        if not math.isfinite(r) or r < 0:
            raise ValueError(f"{stage.name}: invalid radius")
        if not r:
            continue
        if (i + 1 == len(stages) or stages[i+1].phase != "free" or stage.phase != "free"
                or stage.planner != "LIN" or stages[i+1].planner != "LIN"):
            raise ValueError(f"{stage.name}: blend only between two free-space LIN segments")
        outgoing = math.dist(xyz(ends[i+1]), xyz(ends[i+2]))
        incoming = math.dist(xyz(ends[i]), xyz(ends[i+1]))
        if incoming <= r or outgoing <= r + stages[i+1].blend_m:
            raise ValueError(f"{stage.name}: radius too large or intersects next blend")


def batches(stages, blended):
    batch = []
    for stage in stages:
        batch.append(stage)
        if not blended or not stage.blend_m:
            yield batch
            batch = []


def motion(stage, start=None):
    pos = PositionConstraint(link_name=TIP, weight=1.)
    pos.header.frame_id = FRAME
    region = deepcopy(stage.pose)
    region.orientation.x = region.orientation.y = region.orientation.z = 0.
    region.orientation.w = 1.
    pos.constraint_region = BoundingVolume(
        primitives=[SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[.0005])],
        primitive_poses=[region],
    )
    ori = OrientationConstraint(link_name=TIP, orientation=stage.pose.orientation, weight=1.,
                                absolute_x_axis_tolerance=.003, absolute_y_axis_tolerance=.003,
                                absolute_z_axis_tolerance=.003)
    ori.header.frame_id = FRAME
    req = MotionPlanRequest(
        group_name=GROUP, num_planning_attempts=1, allowed_planning_time=3.,
        pipeline_id="ompl" if stage.planner == "OMPL" else PILZ,
        planner_id="" if stage.planner == "OMPL" else stage.planner,
        max_velocity_scaling_factor=.05, max_acceleration_scaling_factor=.05,
        goal_constraints=[Constraints(position_constraints=[pos], orientation_constraints=[ori])],
    )
    if start is not None:
        req.start_state = start
    return req


def fk(node, state):
    req = GetPositionFK.Request(fk_link_names=[TIP], robot_state=state)
    req.header.frame_id = FRAME
    ans = request(node, GetPositionFK, NS + "/compute_fk", req)
    if (ans.error_code.val != MoveItErrorCodes.SUCCESS or len(ans.pose_stamped) != 1
            or ans.pose_stamped[0].header.frame_id != FRAME):
        raise RuntimeError("Wrist FK failed")
    return ans.pose_stamped[0].pose


def terminal_state(start, trajectory):
    tr = trajectory.joint_trajectory
    if (len(tr.joint_names) != len(JOINTS) or set(tr.joint_names) != set(JOINTS)
            or len(tr.points) < 2):
        raise RuntimeError("Unexpected right-arm trajectory")
    stamps = []
    for point in tr.points:
        if len(point.positions) != len(JOINTS) or not all(map(math.isfinite, point.positions)):
            raise RuntimeError("Invalid trajectory positions")
        stamps.append(point.time_from_start.sec * 10**9 + point.time_from_start.nanosec)
    if stamps[0] < 0 or any(b <= a for a, b in zip(stamps, stamps[1:])):
        raise RuntimeError("Expected a strictly timed trajectory")
    state = deepcopy(start)
    slots = {k: i for i, k in enumerate(state.joint_state.name)}
    if max(abs(state.joint_state.position[slots[k]] - q)
           for k, q in zip(tr.joint_names, tr.points[0].positions)) > .002:
        raise RuntimeError("Trajectory does not start at the requested state")
    for p in (tr.points[0], tr.points[-1]):
        if (len(p.velocities) != len(JOINTS) or not all(math.isfinite(v) for v in p.velocities)
                or max(map(abs, p.velocities)) > .001):
            raise RuntimeError("Expected a stop at each trajectory boundary")
    for k, q in zip(tr.joint_names, tr.points[-1].positions):
        state.joint_state.position[slots[k]] = q
    state.joint_state.velocity = []
    state.joint_state.effort = []
    return state, stamps[-1] / 1e9


def check_wrist_bounds(node, start, path):
    tr = path.joint_trajectory
    sample = deepcopy(start)
    slots = {k: i for i, k in enumerate(sample.joint_state.name)}
    minimum_y = minimum_z = math.inf
    for a, b in zip(tr.points, tr.points[1:]):
        for f in (0., .5, 1.):
            for k, qa, qb in zip(tr.joint_names, a.positions, b.positions):
                sample.joint_state.position[slots[k]] = qa + f * (qb - qa)
            p = fk(node, sample).position
            minimum_y = min(minimum_y, p.y)
            minimum_z = min(minimum_z, p.z)
    if minimum_y < Y_MIN or minimum_z < Z_MIN:
        raise RuntimeError(f"Sampled wrist leaves preview limits: {minimum_y=:.4f}, {minimum_z=:.4f}")


def plan_operation(node, seed, stages, blended, check_bounds=False):
    start = deepcopy(seed)
    trajectories, report = [], []
    for stage_batch in batches(stages, blended):
        clock = time.perf_counter()
        stage = stage_batch[0]
        if len(stage_batch) == 1:
            res = request(node, GetMotionPlan, NS + "/plan_kinematic_path",
                          GetMotionPlan.Request(motion_plan_request=motion(stage, start)))
            response = res.motion_plan_response
            path, code = response.trajectory, response.error_code.val
        else:
            seq = GetMotionSequence.Request()
            seq.request.items = [
                MotionSequenceItem(req=motion(s, start if i == 0 else None), blend_radius=s.blend_m)
                for i, s in enumerate(stage_batch)
            ]
            response = request(node, GetMotionSequence, NS + "/plan_sequence_path", seq).response
            code = response.error_code.val
            if code == MoveItErrorCodes.SUCCESS and len(response.planned_trajectories) != 1:
                raise RuntimeError("Expected one continuous same-arm trajectory from Pilz")
            path = response.planned_trajectories[0] if response.planned_trajectories else None
        wall_s = time.perf_counter() - clock
        if code != MoveItErrorCodes.SUCCESS:
            raise RuntimeError(f"{stage.name}: planner error {code}")
        end_state, duration = terminal_state(start, path)
        if check_bounds:
            check_wrist_bounds(node, start, path)
        start = end_state
        actual = fk(node, start)
        expected = stage_batch[-1].pose
        error = math.dist(xyz(actual), xyz(expected))
        dot = abs(sum(a*b for a, b in zip(quaternion(actual), quaternion(expected))))
        angle = 2 * math.acos(min(1., dot))
        if error > .002 or angle > .02:
            raise RuntimeError(f"{stage_batch[-1].name}: endpoint error {error:.4f} m, {angle:.4f} rad")
        report.append(dict(stages=[x.name for x in stage_batch],
                           blend_radii_mm=[1000*x.blend_m if blended else 0. for x in stage_batch],
                           motion_s=duration, plan_wall_s=wall_s,
                           points=len(path.joint_trajectory.points), end_error_mm=1000*error))
        trajectories.append(path)
    return trajectories, report


def smoke_route(origin):
    def moved(x, y, z):
        p = deepcopy(origin)
        p.position.x += x
        p.position.y += y
        p.position.z += z
        return p

    return [
        Stage("demo_lift", moved(0., 0., .035), "LIN", "free", .007),
        Stage("demo_cross", moved(-.04, .02, .035), "LIN", "free", 0.),
        Stage("demo_lower", moved(-.04, .02, .020), "LIN", "guarded", 0.),
    ]


def seeds(node):
    req = GetPlanningScene.Request(components=PlanningSceneComponents(components=3))
    scene = request(node, GetPlanningScene, NS + "/get_planning_scene", req).scene
    if scene.robot_model_name != MODEL or not set(JOINTS) <= set(scene.robot_state.joint_state.name):
        raise RuntimeError("Unexpected or incomplete comparison planning model")
    return scene.robot_state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("baseline", "pilz", "both"), default="both")
    parser.add_argument("--operation", choices=("load", "unload"), default="load")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--smoke", action="store_true")
    src.add_argument("--route", type=Path)
    parser.add_argument("--start-joints", type=Path, help="JSON dictionary of all planning-model joints")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--hold", action="store_true", help="Keep RViz preview alive until Ctrl+C")
    args = parser.parse_args()
    if (os.getenv("ROS_LOCALHOST_ONLY"), os.getenv("ROS_DOMAIN_ID")) != ("1", "73"):
        parser.error("Use ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=73")
    if args.route and not args.start_joints:
        parser.error("Real route review requires an explicit full joint start snapshot")
    try:
        routes = load_route(args.route) if args.route else None
        if routes is not None and args.operation not in routes:
            raise ValueError(f"No route for {args.operation}")
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))
    rclpy.init()
    node = rclpy.create_node("y2m_handle_compare")
    try:
        seed = seeds(node)
        if args.start_joints:
            values = json.loads(args.start_joints.read_text())
            if set(values) != set(seed.joint_state.name) or not all(map(math.isfinite, values.values())):
                raise ValueError("Start snapshot must specify all model joints in SI units")
            seed.joint_state.position = [values[n] for n in seed.joint_state.name]
        else:
            # Nonzero synthetic elbow avoids the neutral singularity.
            ref = Path(__file__).resolve().parents[2] / "docs/y2m_right_fixture_seated_reference_20261208.json"
            data = json.loads(ref.read_text())["joint_state"]
            sample = dict(zip(data["names"], data["positions_rad"]))
            seed.joint_state.position = [
                sample.get(n, q) for n, q in zip(seed.joint_state.name, seed.joint_state.position)
            ]
        seed.joint_state.velocity = []
        seed.joint_state.effort = []
        origin = fk(node, seed)
        stages = smoke_route(origin) if args.smoke else routes[args.operation]
        validate(origin, stages)
        if not args.smoke:
            result = request(node, GetStateValidity, NS + "/check_state_validity",
                             GetStateValidity.Request(robot_state=seed, group_name=GROUP))
            if not result.valid:
                raise RuntimeError("The offline model rejected the provided start state")
        report = dict(preview_only=True, synthetic_route=args.smoke,
                      operation="synthetic" if args.smoke else args.operation,
                      scene="model_only_no_workcell_or_payload", variants={})
        pubs = []
        for name in ("baseline", "pilz") if args.variant == "both" else (args.variant,):
            paths, overview = plan_operation(node, seed, stages, name == "pilz",
                                             check_bounds=not args.smoke)
            report["variants"][name] = dict(
                groups=overview, motion_s=sum(x["motion_s"] for x in overview),
                plan_wall_s=sum(x["plan_wall_s"] for x in overview),
            )
            pub = node.create_publisher(
                DisplayTrajectory, f"{NS}/{name}_preview",
                QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
            )
            msg = DisplayTrajectory(model_id=MODEL, trajectory_start=seed, trajectory=paths)
            pubs.append((pub, msg))
            pub.publish(msg)
        if args.report:
            with args.report.open("x") as stream:
                json.dump(report, stream, indent=2)
                stream.write("\n")
        print(json.dumps(report, indent=2), flush=True)
        if args.hold:
            def publish():
                for pub, msg in pubs:
                    pub.publish(msg)
            node.create_timer(2., publish)
            rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
