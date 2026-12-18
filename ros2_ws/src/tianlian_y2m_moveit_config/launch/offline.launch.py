"""Load a Y2-M model for isolated geometric planning, never a controller."""

import os
from pathlib import Path
from xml.etree import ElementTree

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    if os.environ.get("ROS_LOCALHOST_ONLY") != "1":
        raise RuntimeError("Y2-M offline launch requires ROS_LOCALHOST_ONLY=1")
    model = "y2_m_ds_705vg_description"
    vendor = Path(get_package_share_directory(model))
    config = Path(get_package_share_directory("tianlian_y2m_moveit_config"))
    urdf = (vendor / "urdf" / f"{model}.urdf").read_text(encoding="utf-8")
    if os.environ.get("Y2M_OFFLINE_HH_HEAD_PITCH") == "1":
        root = ElementTree.fromstring(urdf)
        pitch = root.find("joint[@name='head_joint2']")
        axis, limit = pitch.find("axis"), pitch.find("limit")
        if (axis.get("xyz"), limit.get("lower"), limit.get("upper")) != ("0 0 -1", "-0.56", "0"):
            raise RuntimeError("Unexpected vendor head pitch model")
        # HH feedback is positive down; keep the original origin and geometry.
        axis.set("xyz", "0 0 1")
        limit.set("lower", "0")
        limit.set("upper", "0.436332313")
        urdf = ElementTree.tostring(root, encoding="unicode")
    description = {"robot_description": urdf}
    semantic = {
        "robot_description_semantic": (
            config / "config" / "y2m_offline.srdf"
        ).read_text(encoding="utf-8"),
    }
    namespace = "y2m_offline"
    # No timing adapter: vendor URDF does not provide usable arm speed limits.
    planning = {
        "planning_pipelines": ["ompl"],
        "default_planning_pipeline": "ompl",
        "ompl": {
            "planning_plugin": "ompl_interface/OMPLPlanner",
            "request_adapters": "",
        },
        "allow_trajectory_execution": False,
        "disable_capabilities": (
            "move_group/MoveGroupExecuteTrajectoryAction "
            "move_group/MoveGroupMoveAction"
        ),
    }
    return LaunchDescription([
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            namespace=namespace,
            parameters=[description],
            remappings=[("/tf", "tf"), ("/tf_static", "tf_static")],
        ),
        Node(
            package="joint_state_publisher",
            executable="joint_state_publisher",
            namespace=namespace,
        ),
        Node(
            package="moveit_ros_move_group",
            executable="move_group",
            namespace=namespace,
            parameters=[description, semantic, planning],
            remappings=[
                ("/joint_states", "joint_states"),
                ("/tf", "tf"),
                ("/tf_static", "tf_static"),
            ],
            output="screen",
        ),
    ])
