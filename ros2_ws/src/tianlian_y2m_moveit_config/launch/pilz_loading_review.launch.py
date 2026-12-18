"""Exact saved Y2-M model, isolated Pilz review services, no execution capability."""

import os
from pathlib import Path
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != ("73", "1"):
        raise RuntimeError("Review requires isolated domain 73 / localhost_only=1")
    root = Path(__file__).resolve().parents[4]
    model = root / "outputs/y2m_ik_audit_20261209_182659/robot_description.xml"
    semantic = root / "outputs/y2m_ik_audit_20261209_182659/robot_description_semantic.xml"
    params = {
        "robot_description": model.read_text(),
        "robot_description_semantic": semantic.read_text(),
        "robot_description_kinematics": {
            name: {"kinematics_solver": "kdl_kinematics_plugin/KDLKinematicsPlugin",
                   "kinematics_solver_timeout": .1,
                   "epsilon": 1e-8, "max_solver_iterations": 1000}
            for name in ("armleft_group", "armright_group")},
        "robot_description_planning": {
            "joint_limits": {
                f"{side}_tl_robot_joint{i}": {
                    "has_velocity_limits": True, "max_velocity": 3.14,
                    "has_acceleration_limits": True, "max_acceleration": 4.71}
                for side in ("left", "right") for i in range(1, 8)},
            "cartesian_limits": {
                "max_trans_vel": 1.0, "max_trans_acc": 2.25,
                "max_trans_dec": -5.0, "max_rot_vel": 1.57}},
        "planning_pipelines": ["pilz_industrial_motion_planner"],
        "default_planning_pipeline": "pilz_industrial_motion_planner",
        "pilz_industrial_motion_planner": {
            "planning_plugin": "pilz_industrial_motion_planner/CommandPlanner",
            "request_adapters": ""},
        "allow_trajectory_execution": False,
        "capabilities": "pilz_industrial_motion_planner/MoveGroupSequenceService",
        "disable_capabilities": "move_group/MoveGroupExecuteTrajectoryAction move_group/MoveGroupMoveAction",
    }
    return LaunchDescription([Node(
        package="moveit_ros_move_group", executable="move_group", namespace="y2m_pilz",
        parameters=[params], output="screen")])
