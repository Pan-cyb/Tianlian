"""Shared ROS configuration arguments; no machine-specific home-directory defaults."""

from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from .configuration import Configuration


def load_node_configuration(node):
    share = Path(get_package_share_directory("k1_assembly"))
    config_dir = node.declare_parameter("config_dir", str(share / "config")).value
    data_root = node.declare_parameter("data_root", "").value
    configuration = Configuration(config_dir, data_root or None)
    # Source assets are installed alongside config in the same package share.
    return configuration
