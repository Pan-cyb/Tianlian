"""Plan against the confirmed right-arm boundary and publish a preview only."""

from copy import deepcopy
import math
import os

from geometry_msgs.msg import Pose
from moveit_msgs.msg import (
    BoundingVolume, Constraints, DisplayTrajectory, JointConstraint,
    MoveItErrorCodes, PlanningSceneComponents, PositionConstraint,
)
from moveit_msgs.srv import GetMotionPlan, GetPlanningScene, GetPositionFK, GetPositionIK
import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile
from shape_msgs.msg import SolidPrimitive

from preview_y2m_live import MODEL, request


FRAME = "base_link"
GROUP = "armright_group"
TIP = "right_tl_robot_link7"
JOINTS = [f"right_tl_robot_joint{i}" for i in range(1, 8)]
# Seated fixture reference (0.824033 m) minus 50 mm in base_link.
Y_MIN, Z_MIN = -0.585775, 0.774033
TOPIC = "/tianlian_preview/right_boundary_path"


def boundary():
    pose = Pose()
    pose.orientation.w = 1.0
    pose.position.y = Y_MIN + 2.0
    pose.position.z = Z_MIN + 2.0
    region = BoundingVolume(
        primitives=[SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[4.0, 4.0, 4.0])],
        primitive_poses=[pose],
    )
    rule = PositionConstraint(link_name=TIP, constraint_region=region, weight=1.0)
    rule.header.frame_id = FRAME
    return Constraints(name="right_tip_above_and_inward", position_constraints=[rule])


def fk(node, state):
    req = GetPositionFK.Request(fk_link_names=[TIP], robot_state=state)
    req.header.frame_id = FRAME
    res = request(node, GetPositionFK, "/compute_fk", req)
    if res.error_code.val != MoveItErrorCodes.SUCCESS or len(res.pose_stamped) != 1:
        raise RuntimeError(f"FK failed: {res.error_code.val}")
    pose = res.pose_stamped[0]
    if pose.header.frame_id != FRAME:
        raise RuntimeError(f"Unexpected FK frame: {pose.header.frame_id}")
    return pose


def ik(node, start, goal):
    req = GetPositionIK.Request()
    req.ik_request.group_name = GROUP
    req.ik_request.ik_link_name = TIP
    req.ik_request.robot_state = start
    req.ik_request.pose_stamped = goal
    req.ik_request.avoid_collisions = True
    req.ik_request.timeout.nanosec = 500_000_000
    res = request(node, GetPositionIK, "/compute_ik", req)
    if res.error_code.val != MoveItErrorCodes.SUCCESS:
        raise RuntimeError(f"IK failed: {res.error_code.val}")
    return dict(zip(res.solution.joint_state.name, res.solution.joint_state.position))


def plan(node, start, goal):
    req = GetMotionPlan.Request()
    m = req.motion_plan_request
    m.group_name, m.pipeline_id = GROUP, "ompl"
    m.start_state = start
    m.allowed_planning_time, m.num_planning_attempts = 3.0, 1
    m.max_velocity_scaling_factor = m.max_acceleration_scaling_factor = 0.05
    m.path_constraints = boundary()
    m.goal_constraints = [Constraints(joint_constraints=[
        JointConstraint(joint_name=k, position=goal[k], tolerance_above=0.0005,
                        tolerance_below=0.0005, weight=1.0)
        for k in JOINTS
    ])]
    return request(node, GetMotionPlan, "/plan_kinematic_path", req).motion_plan_response


def checked_path(node, response):
    start = response.trajectory_start
    trajectory = response.trajectory.joint_trajectory
    if set(trajectory.joint_names) != set(JOINTS) or len(trajectory.points) < 2:
        raise RuntimeError("Unexpected right-arm path")
    sample = deepcopy(start)
    slot = {name: i for i, name in enumerate(sample.joint_state.name)}
    points = [p.positions for p in trajectory.points]
    yz = []
    for a, b in zip(points, points[1:]):
        for t in (0, 0.25, 0.5, 0.75, 1.0):
            for i, name in enumerate(trajectory.joint_names):
                sample.joint_state.position[slot[name]] = a[i] + t * (b[i] - a[i])
            p = fk(node, sample).pose.position
            if not all(math.isfinite(v) for v in (p.y, p.z)):
                raise RuntimeError("Non-finite trajectory FK")
            yz.append((p.y, p.z))
    y, z = min(v[0] for v in yz), min(v[1] for v in yz)
    if y < Y_MIN or z < Z_MIN:
        raise RuntimeError(f"Sampled trajectory crossed the boundary: {y=:.6f}, {z=:.6f}")
    return y, z, len(yz)


def main():
    if (os.getenv("ROS_DOMAIN_ID"), os.getenv("ROS_LOCALHOST_ONLY")) != ("25", "0"):
        raise SystemExit("Use ROS_DOMAIN_ID=25 ROS_LOCALHOST_ONLY=0")
    rclpy.init()
    node = rclpy.create_node("y2m_right_boundary_plan_only", enable_rosout=False,
                             start_parameter_services=False)
    try:
        scene = request(node, GetPlanningScene, "/get_planning_scene",
                        GetPlanningScene.Request(components=PlanningSceneComponents(components=3))).scene
        if scene.robot_model_name != MODEL:
            raise RuntimeError(f"Unexpected model: {scene.robot_model_name}")
        start = scene.robot_state
        origin = fk(node, start)
        p = origin.pose.position
        print(f"Start Y={p.y:.6f}, Z={p.z:.6f}; min Y={Y_MIN:.6f}, Z={Z_MIN:.6f}", flush=True)
        if p.y < Y_MIN or p.z < Z_MIN:
            raise RuntimeError("Start is outside the confirmed preview boundary")
        for label, y, z in (
            ("inside", max(p.y, Y_MIN) + 0.015, max(p.z, Z_MIN) + 0.015),
            ("below", max(p.y, Y_MIN) + 0.015, Z_MIN - 0.015),
            ("right", Y_MIN - 0.015, max(p.z, Z_MIN) + 0.015),
        ):
            target = deepcopy(origin)
            target.pose.position.y, target.pose.position.z = y, z
            joints = ik(node, start, target)
            result = plan(node, start, joints)
            code = result.error_code.val
            print(f"{label}: MoveIt {code}, points "
                  f"{len(result.trajectory.joint_trajectory.points)}", flush=True)
            if label == "inside":
                if code != MoveItErrorCodes.SUCCESS:
                    raise RuntimeError("In-bound plan failed")
                inside = result
            elif code == MoveItErrorCodes.SUCCESS:
                raise RuntimeError(f"Unexpected planning success for {label} goal")
        y, z, samples = checked_path(node, inside)
        print(f"Checked {samples} FK samples: min Y={y:.6f}, min Z={z:.6f}", flush=True)
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        pub = node.create_publisher(DisplayTrajectory, TOPIC, qos)
        msg = DisplayTrajectory(model_id=MODEL, trajectory=[inside.trajectory],
                                trajectory_start=inside.trajectory_start)
        pub.publish(msg)
        node.create_timer(1.0, lambda: pub.publish(msg))
        print(f"Preview on {TOPIC}; Ctrl+C to close. No execution client.", flush=True)
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
