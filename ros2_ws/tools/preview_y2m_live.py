"""Request a left-arm plan and publish its visualization, never an execution goal."""

import math
import os
import time

import rclpy
from moveit_msgs.msg import (
    Constraints,
    DisplayTrajectory,
    JointConstraint,
    MoveItErrorCodes,
    PlanningSceneComponents,
)
from moveit_msgs.srv import GetMotionPlan, GetPlanningScene, GetStateValidity
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import JointState


GROUP = "armleft_group"
MODEL = "y2_m_ds_705vg_description"
JOINTS = [f"left_tl_robot_joint{i}" for i in range(1, 8)]
ARM_JOINTS = JOINTS + [f"right_tl_robot_joint{i}" for i in range(1, 8)]


def request(node, srv, name, payload):
    client = node.create_client(srv, name)
    try:
        if not client.wait_for_service(timeout_sec=4):
            raise RuntimeError(f"Service unavailable: {name}")
        future = client.call_async(payload)
        rclpy.spin_until_future_complete(node, future, timeout_sec=8)
        if not future.done():
            raise RuntimeError(f"Service timed out: {name}")
        return future.result()
    finally:
        node.destroy_client(client)


def sample_for(node, seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.05)


def main():
    if (os.getenv("ROS_DOMAIN_ID"), os.getenv("ROS_LOCALHOST_ONLY")) != ("25", "0"):
        raise SystemExit("Use the live Y2-M network: ROS_DOMAIN_ID=25 ROS_LOCALHOST_ONLY=0")

    rclpy.init()
    node = rclpy.create_node(
        "y2m_plan_preview_only", enable_rosout=False, start_parameter_services=False
    )
    feedback = {}

    def receive(msg):
        joints = dict(zip(msg.name, msg.position))
        if all(k in joints and math.isfinite(joints[k]) for k in ARM_JOINTS):
            feedback[(msg.header.stamp.sec, msg.header.stamp.nanosec)] = joints

    node.create_subscription(
        JointState, "/tl_driver/current_joint_states", receive, qos_profile_sensor_data
    )
    display = node.create_publisher(
        DisplayTrajectory, "/tianlian_preview/display_path",
        QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
    )
    try:
        deadline = time.monotonic() + 8
        while len(feedback) < 2 and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.15)
        if len(feedback) < 2:
            raise RuntimeError("No continuous dual-arm feedback")
        scene = request(
            node, GetPlanningScene, "/get_planning_scene",
            GetPlanningScene.Request(components=PlanningSceneComponents(components=3)),
        ).scene
        if scene.robot_model_name != MODEL:
            raise RuntimeError(f"Unexpected model: {scene.robot_model_name}")
        start = scene.robot_state
        joints = dict(zip(start.joint_state.name, start.joint_state.position))
        measured = feedback[max(feedback)]
        if any(
            k not in joints or not math.isfinite(joints[k])
            or abs(joints[k] - measured[k]) > math.radians(0.5)
            for k in ARM_JOINTS
        ):
            raise RuntimeError("Planning scene arm positions do not match live feedback")
        validity = request(
            node, GetStateValidity, "/check_state_validity",
            GetStateValidity.Request(robot_state=start, group_name=GROUP),
        )
        if not validity.valid:
            contacts = [(c.contact_body_1, c.contact_body_2) for c in validity.contacts]
            raise RuntimeError(f"MoveIt rejected the current start state: {contacts}")
        fixed = [joints[k] for k in JOINTS]
        target = fixed.copy()
        target[0] += math.radians(1)
        print(f"Plan only: {GROUP}, J1 {math.degrees(fixed[0]):.3f} -> "
              f"{math.degrees(target[0]):.3f} deg; other goals unchanged", flush=True)
        req = GetMotionPlan.Request()
        motion = req.motion_plan_request
        motion.group_name = GROUP
        motion.pipeline_id = "ompl"
        motion.num_planning_attempts = 1
        motion.allowed_planning_time = 3.0
        motion.max_velocity_scaling_factor = 0.05
        motion.max_acceleration_scaling_factor = 0.05
        motion.start_state = start
        motion.goal_constraints = [Constraints(joint_constraints=[
            JointConstraint(
                joint_name=name, position=value, tolerance_above=0.001,
                tolerance_below=0.001, weight=1.0,
            )
            for name, value in zip(JOINTS, target)
        ])]
        result = request(node, GetMotionPlan, "/plan_kinematic_path", req).motion_plan_response
        if result.error_code.val != MoveItErrorCodes.SUCCESS:
            raise RuntimeError(f"MoveIt planning error: {result.error_code.val}")
        trajectory = result.trajectory.joint_trajectory
        if set(trajectory.joint_names) != set(JOINTS) or len(trajectory.points) < 2:
            raise RuntimeError("Unexpected trajectory contents")
        degrees = {
            k: max(abs(math.degrees(point.positions[i] - joints[k]))
                   for point in trajectory.points)
            for i, k in enumerate(trajectory.joint_names)
        }
        if degrees[JOINTS[0]] > 1.15 or any(degrees[k] > 0.15 for k in JOINTS[1:]):
            raise RuntimeError(f"Not a small single-joint path: {degrees}")
        end = trajectory.points[-1].time_from_start
        print(f"Plan: {len(trajectory.points)} points, "
              f"planned duration {end.sec + end.nanosec / 1e9:.3f} s")
        print("Maximum preview offsets (deg):", [round(degrees[k], 4) for k in JOINTS])
        sample_for(node, 0.5)
        print(f"RViz preview subscribers: {display.get_subscription_count()}", flush=True)
        display.publish(DisplayTrajectory(
            model_id=MODEL, trajectory=[result.trajectory],
            trajectory_start=result.trajectory_start,
        ))
        sample_for(node, 3.0)
    finally:
        if feedback:
            first, last = min(feedback), max(feedback)
            span = (last[0] - first[0]) + (last[1] - first[1]) / 1e9
            print(f"Observed {len(feedback)} joint samples over {span:.3f} s")
            for side, names in (("left", JOINTS), ("right", ARM_JOINTS[7:])):
                peaks = [
                    math.degrees(max(s[k] for s in feedback.values()) -
                                 min(s[k] for s in feedback.values()))
                    for k in names
                ]
                print(f"Measured {side} peak-to-peak max: {max(peaks):.4f} deg")
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
