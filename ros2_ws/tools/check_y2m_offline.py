"""Smoke-test the isolated Y2-M model and planning service without executing."""

import math
import os

import rclpy
from moveit_msgs.msg import Constraints, JointConstraint, MoveItErrorCodes
from moveit_msgs.srv import GetMotionPlan, GetStateValidity
from rcl_interfaces.msg import ParameterType
from rcl_interfaces.srv import GetParameters
from rclpy.action import get_action_names_and_types
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState
from tf2_msgs.msg import TFMessage


NAMESPACE = "/y2m_offline"


def request(node, service_type, suffix, req):
    client = node.create_client(service_type, NAMESPACE + suffix)
    if not client.wait_for_service(timeout_sec=10.0):
        raise RuntimeError(f"Missing service: {suffix}")
    future = client.call_async(req)
    rclpy.spin_until_future_complete(node, future, timeout_sec=10.0)
    if not future.done():
        raise RuntimeError(f"Service timed out: {suffix}")
    return future.result()


def main():
    if os.environ.get("ROS_LOCALHOST_ONLY") != "1":
        raise RuntimeError("Use ROS_LOCALHOST_ONLY=1 and the isolated offline graph")
    rclpy.init()
    node = rclpy.create_node("check_y2m_offline")
    state = None
    frames = set()

    def receive_state(message):
        nonlocal state
        state = message

    def receive_tf(message):
        frames.update(tf.child_frame_id for tf in message.transforms)

    node.create_subscription(JointState, NAMESPACE + "/joint_states", receive_state, 10)
    node.create_subscription(TFMessage, NAMESPACE + "/tf", receive_tf, 10)
    node.create_subscription(
        TFMessage, NAMESPACE + "/tf_static", receive_tf,
        QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL),
    )
    try:
        params = request(node, GetParameters, "/move_group/get_parameters",
                         GetParameters.Request(names=["allow_trajectory_execution"]))
        enabled = params.values[0]
        if enabled.type != ParameterType.PARAMETER_BOOL or enabled.bool_value:
            raise RuntimeError("Trajectory execution is not explicitly disabled")
        forbidden = {NAMESPACE + "/move_action", NAMESPACE + "/execute_trajectory"}
        if forbidden.intersection(name for name, _ in get_action_names_and_types(node)):
            raise RuntimeError("Offline graph exposes a MoveIt execution action")
        left = [f"left_tl_robot_joint{i}" for i in range(1, 8)]
        right = [f"right_tl_robot_joint{i}" for i in range(1, 8)]
        expected = set(left + right + ["torso_lift_joint", "head_joint1", "head_joint2"])
        wrists = {"left_tl_robot_link7", "right_tl_robot_link7"}
        if state is None or set(state.name) != expected or not wrists.issubset(frames):
            raise RuntimeError(f"Incomplete synthetic joint state or wrist TF: {frames}")
        if not all(math.isfinite(value) for value in state.position):
            raise RuntimeError("Nonfinite synthetic joint state")
        print(f"Synthetic joint state: {len(state.name)} joints; both wrist TFs present")

        # Try a few symmetric model-only poses if the default state is in collision.
        neutral = dict(zip(state.name, state.position))
        valid_req = GetStateValidity.Request(group_name="both_arms")
        for offset in (0.0, 0.3, -0.3, 0.6, -0.6):
            state.position = [
                neutral[name] + (offset if name == left[1] else
                                 -offset if name == right[1] else 0.0)
                for name in state.name
            ]
            valid_req.robot_state.joint_state = state
            valid = request(node, GetStateValidity, "/check_state_validity", valid_req)
            if valid.valid:
                break
        else:
            contacts = [(item.contact_body_1, item.contact_body_2) for item in valid.contacts]
            raise RuntimeError(f"No accepted synthetic start state; last contacts: {contacts}")

        joints = dict(zip(state.name, state.position))
        for group, selected in (("left_arm", left), ("right_arm", right)):
            req = GetMotionPlan.Request()
            motion = req.motion_plan_request
            motion.group_name = group
            motion.pipeline_id = "ompl"
            motion.allowed_planning_time = 3.0
            motion.num_planning_attempts = 1
            motion.start_state = valid_req.robot_state
            motion.goal_constraints = [Constraints(joint_constraints=[
                JointConstraint(
                    joint_name=name, position=joints[name] + (0.02 if name == selected[1] else 0.0),
                    tolerance_above=0.001, tolerance_below=0.001, weight=1.0,
                ) for name in selected
            ])]
            result = request(node, GetMotionPlan, "/plan_kinematic_path", req).motion_plan_response
            trajectory = result.trajectory.joint_trajectory
            if (result.error_code.val != MoveItErrorCodes.SUCCESS or
                    set(trajectory.joint_names) != set(selected) or len(trajectory.points) < 2):
                raise RuntimeError(f"{group} planning failed: {result.error_code.val}")
            if any(point.time_from_start.sec or point.time_from_start.nanosec
                   for point in trajectory.points):
                raise RuntimeError(f"{group} is expected to return untimed geometry")
            print(f"{group}: {len(trajectory.points)} untimed path points")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
