"""Start business nodes; robot driver, MoveIt and camera image driver stay external."""

import json
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, LogInfo
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def flag(text):
    return str(text).strip().lower() in {"1", "true", "yes", "on"}


def relay_requested(context):
    """解析继电器开关，enable_screwdriver 作为已废弃别名继续生效。

    ROS2 的 launch 对未声明参数是静默忽略的，旧名 enable_screwdriver 若不处理，
    看起来像生效了但实际仍是默认值；矛盾时直接报错，避免“以为关了其实开着”。
    """
    relay = LaunchConfiguration("enable_relay").perform(context).strip()
    legacy = LaunchConfiguration("enable_screwdriver").perform(context).strip()
    if relay and legacy and flag(relay) != flag(legacy):
        raise RuntimeError(
            f"enable_relay:={relay} 与已废弃的 enable_screwdriver:={legacy} 取值矛盾；"
            "只保留 enable_relay"
        )
    if legacy:
        return flag(legacy), f"enable_screwdriver 已改名为 enable_relay，本次按 {legacy} 处理"
    return flag(relay) if relay else True, None


def nodes(context):
    directory = LaunchConfiguration("config_dir").perform(context)
    root = LaunchConfiguration("data_root").perform(context)
    station = json.loads((Path(directory) / "station.json").read_text())
    parameters = {"config_dir": directory, "data_root": root}
    from moveit_configs_utils import MoveItConfigsBuilder
    from k1_motion.processing_config import load_motion_config, moveit_parameters
    processing = load_motion_config(directory)
    model = MoveItConfigsBuilder("jaka_k1", package_name="jaka_k1_moveit_config").to_moveit_configs()
    relay_on, notice = relay_requested(context)
    actions = [
        LogInfo(
            msg="Requires existing move_group, k1_moveit_server, robot_state_publisher and camera RGB driver."
        ),
        Node(
            package="k1_assembly",
            executable="planner_node",
            output="screen",
            parameters=[parameters],
        ),
        Node(
            package="k1_assembly",
            executable="left_arm_node",
            output="screen",
            parameters=[parameters],
        ),
        Node(
            package="k1_assembly",
            executable="right_arm_node",
            output="screen",
            parameters=[parameters],
        ),
        Node(
            package="k1_perception",
            executable="main_camera_node",
            output="screen",
            parameters=[parameters],
        ),
    ]
    if processing.get("joint_limits"):
        actions.append(Node(package="jaka_k1_planner", executable="k1_trajectory_processor",
            output="screen", parameters=[model.robot_description, model.robot_description_semantic,
                moveit_parameters(processing), {"motion_config": str(Path(directory)/"motion_limits.json")}]))
    if notice:
        actions.append(LogInfo(msg=notice))
    if not relay_on:
        actions.append(LogInfo(msg="io808_relay_node disabled: cylinders and screwdriver are not driven"))
        return actions
    actions.append(
        Node(
            package="io808_relay",
            executable="io808_relay_node",
            output="screen",
            parameters=[
                {
                    "ip": station["relay"]["host"],
                    "port": station["relay"]["port"],
                    "slave_id": station["relay"]["slave_id"],
                    "socket_timeout": station["relay"]["socket_timeout"],
                    "state_rate_hz": station["relay"]["state_rate_hz"],
                }
            ],
        )
    )
    return actions


def generate_launch_description():
    share = Path(get_package_share_directory("k1_assembly"))
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "data_root",
                default_value="",
                description="Bundled data root; empty uses data beside config_dir",
            ),
            DeclareLaunchArgument("config_dir", default_value=str(share / "config")),
            DeclareLaunchArgument(
                "enable_relay",
                default_value="",
                description="Start the USR-IO808 relay node (default true); set false to skip all IO",
            ),
            DeclareLaunchArgument(
                "enable_screwdriver",
                default_value="",
                description="Deprecated alias of enable_relay; a contradictory value is rejected",
            ),
            OpaqueFunction(function=nodes),
        ]
    )
