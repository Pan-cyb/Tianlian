"""Exact saved model, isolated full-cycle planning only, no control interfaces."""

import os
from pathlib import Path
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    if (os.getenv("ROS_DOMAIN_ID"), os.getenv("ROS_LOCALHOST_ONLY")) != ("73", "1"):
        raise RuntimeError("Full-cycle review requires domain73 / localhost_only1")
    root = Path(__file__).resolve().parents[4]
    source = root / "outputs/y2m_ik_audit_20261209_182659"
    params = {
        "robot_description": (source / "robot_description.xml").read_text(),
        "robot_description_semantic": (source / "robot_description_semantic.xml").read_text(),
        "robot_description_kinematics": {
            f"arm{arm}_group": {
                "kinematics_solver": "kdl_kinematics_plugin/KDLKinematicsPlugin",
                "kinematics_solver_timeout": .1, "epsilon": 1e-8,
                "max_solver_iterations": 1000} for arm in ("left", "right")},
        "robot_description_planning": {"joint_limits": {
            f"{arm}_tl_robot_joint{i}": {
                "has_velocity_limits": True, "max_velocity": 3.14,
                "has_acceleration_limits": True, "max_acceleration": 4.71}
            for arm in ("left", "right") for i in range(1, 8)}},
        "planning_pipelines": ["ompl"],
        "default_planning_pipeline": "ompl",
        "ompl": {
            "planning_plugin": "ompl_interface/OMPLPlanner",
            "request_adapters": "default_planner_request_adapters/AddTimeOptimalParameterization",
            "planner_configs": {"RRTConnect": {"type": "geometric::RRTConnect", "range": 0.0}},
            "armleft_group": {"planner_configs": ["RRTConnect"]},
            "armright_group": {"planner_configs": ["RRTConnect"]}},
        "allow_trajectory_execution": False,
        "disable_capabilities": (
            "move_group/MoveGroupExecuteTrajectoryAction move_group/MoveGroupMoveAction"),
    }
    return LaunchDescription([Node(
        package="moveit_ros_move_group", executable="move_group", namespace="y2m_cycle",
        parameters=[params], output="screen")])
