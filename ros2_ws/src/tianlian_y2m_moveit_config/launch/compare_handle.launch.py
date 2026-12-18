"""Isolated Y2-M planning services for baseline/Pilz comparison."""

import os
from pathlib import Path
from xml.etree import ElementTree

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    if (os.environ.get("ROS_LOCALHOST_ONLY"), os.environ.get("ROS_DOMAIN_ID")) != ("1", "73"):
        raise RuntimeError("Use the isolated comparison graph: ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=73")
    model = "y2_m_ds_705vg_description"
    share = Path(get_package_share_directory(model))
    config = Path(get_package_share_directory("tianlian_y2m_moveit_config"))
    root = ElementTree.fromstring((share / "urdf" / f"{model}.urdf").read_text())
    pitch = root.find("joint[@name='head_joint2']")
    pitch.find("axis").set("xyz", "0 0 1")
    pitch.find("limit").attrib.update(lower="0", upper="0.436332313")
    description = {"robot_description": ElementTree.tostring(root, encoding="unicode")}
    semantic = {"robot_description_semantic": (config / "config/y2m_offline.srdf").read_text()}
    # The copied vendor MoveIt limits provide simulation timing, not hardware clearance.
    limits = {
        f"{side}_tl_robot_joint{i}": {
            "has_velocity_limits": True, "max_velocity": 3.14,
            "has_acceleration_limits": True, "max_acceleration": 4.71,
        }
        for side in ("left", "right") for i in range(1, 8)
    }
    params = {
        "robot_description_kinematics": {
            side + "_arm": {
                "kinematics_solver": "kdl_kinematics_plugin/KDLKinematicsPlugin",
                "kinematics_solver_timeout": .05,
            }
            for side in ("left", "right")
        },
        "robot_description_planning": {
            "joint_limits": limits,
            "cartesian_limits": {
                "max_trans_vel": 1.0, "max_trans_acc": 2.25,
                "max_trans_dec": -5.0, "max_rot_vel": 1.57,
            },
        },
        # Humble's sequence capability dispatches to the MoveGroup default pipeline.
        "planning_pipelines": ["pilz_industrial_motion_planner", "ompl"],
        "default_planning_pipeline": "pilz_industrial_motion_planner",
        "ompl": {
            "planning_plugin": "ompl_interface/OMPLPlanner",
            "request_adapters": "default_planner_request_adapters/AddTimeOptimalParameterization",
        },
        "pilz_industrial_motion_planner": {
            "planning_plugin": "pilz_industrial_motion_planner/CommandPlanner",
            "request_adapters": "",
        },
        "allow_trajectory_execution": False,
        "capabilities": "pilz_industrial_motion_planner/MoveGroupSequenceService",
        "disable_capabilities": (
            "move_group/MoveGroupExecuteTrajectoryAction move_group/MoveGroupMoveAction"
        ),
    }
    return LaunchDescription([
        DeclareLaunchArgument("rviz_config", default_value=""),
        DeclareLaunchArgument("with_rviz", default_value="false"),
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             parameters=[description]),
        Node(package="joint_state_publisher", executable="joint_state_publisher"),
        Node(package="moveit_ros_move_group", executable="move_group", namespace="y2m_compare",
             parameters=[description, semantic, params],
             remappings=[("joint_states", "/joint_states")], output="screen"),
        Node(package="rviz2", executable="rviz2", parameters=[description, semantic],
             arguments=["-d", LaunchConfiguration("rviz_config")],
             condition=IfCondition(LaunchConfiguration("with_rviz")), output="screen"),
    ])
