#!/usr/bin/env bash
# Open the stock MoveIt panel with a local warehouse, not a hardware interlock.
set -eo pipefail
tools=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$tools/../.." && pwd)
store="$root/outputs/y2m_rviz_warehouse"
plugin="$store/opt/ros/humble"
db="$store/right_constraints.sqlite"
source /opt/ros/humble/setup.bash
source "$root/fd_ws/rviz_install/local_setup.bash"
export AMENT_PREFIX_PATH="$plugin:$AMENT_PREFIX_PATH"
export LD_LIBRARY_PATH="$plugin/lib:$LD_LIBRARY_PATH"
if [[ ! -f "$db" ]]; then
    printf 'Missing local MoveIt constraint database: %s\n' "$db" >&2
    exit 1
fi
printf '%s\n' \
    'RViz starts without an active boundary. In Context, click Connect.' \
    'In Planning > Path Constraints, select "Y2M right wrist - above and inward".' \
    'If the selection is None, the right-wrist boundary is not active.' >&2
ROS_DOMAIN_ID=25 ROS_LOCALHOST_ONLY=0 exec rviz2 -d "$tools/y2m_right_constraints.rviz" \
    --ros-args -r __node:=rviz_y2m_right_constraints \
    --params-file "$tools/y2m_rviz_kinematics.yaml" \
    -p "warehouse_host:=$db" -p warehouse_port:=0 \
    -p warehouse_plugin:=warehouse_ros_sqlite::DatabaseConnection
