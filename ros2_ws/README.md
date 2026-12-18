# 天链 Y2-M ROS 2 工作区

这是 `k1_codex_ws` 现有工作站工程的移植工作区，目标是天链 Y2-M。目前是**离线模型和几何规划底座**，不是现场驱动包。

| 目录 | 用途 |
| --- | --- |
| `src/y2_m_ds_705vg_description` | 共享盘厂家包原样导入，保留 URDF 和网格，不改原模型。 |
| `src/tianlian_y2m_moveit_config` | 本地离线 SRDF、三组规划组（`left_arm`、`right_arm`、`both_arms`）及启动文件。 |
| `src/k1_assembly*`、`src/k1_motion`、`src/k1_perception` | 从 `/home/pan/k1_codex_ws/src_codex` 复制的实际业务源码。原工作区未改。当前只编译和检查导入，不启动业务节点。 |

复制的 K1 包只改了构建/安装声明：补接口包 `ament_cmake` 类型；在 Y2-M 工作区移除旧 JAKA/继电器启动依赖，不安装旧业务 launch。原 JAKA 工位和教学数据仅保留供移植对照，禁止作为天链配置使用。

## 编译和离线验证

使用 Ubuntu 上的 ROS 2 Humble 和 MoveIt 2。开干净终端，不加载 JAKA 或其他机械臂工作区，也不用上层 DMP 的 `.venv`。

```bash
cd /home/pan/Tianlian/ros2_ws
source /opt/ros/humble/setup.bash
colcon build --cmake-args -DBUILD_TESTING=OFF
source install/local_setup.bash
ros2 interface show k1_assembly_interfaces/action/Execute
```

下面两条分别在两个终端运行，两个终端都加载上面的 overlay。`offline.launch.py` 不加载任何硬件控制器，以 `ROS_LOCALHOST_ONLY=1` 运行，使用 `/y2m_offline` 下的合成关节状态和 TF；MoveIt 执行被禁止，也不提供执行 Action。

```bash
# 终端 1；结束时 Ctrl+C
ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=72 ros2 launch tianlian_y2m_moveit_config offline.launch.py

# 终端 2；从 ros2_ws 运行
ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=72 /usr/bin/python3 -B tools/check_y2m_offline.py
```

冒烟测试检查双腕 TF、17 个合成活动关节、执行禁用和双臂各一段关节几何路径。厂家 URDF 的 14 个臂关节速度字段全为 `0`，所以未补填速度/加速度、未配置时间参数化，也没有配置生产 IK/TCP。离线 SRDF 只屏蔽模型测试中重叠的相邻连杆及腕部相机网格对，不是现场碰撞矩阵。还没有真实桌面、治具、右臂电批、停靠姿态或夹持模型；通过此测试不代表具备抓放能力。日志中缺少 IK、占据地图传感器和控制器的提示对应这些未配置项。

要在离线模型试用 `hh_y2` 头部俯仰候选修正，启动 `offline.launch.py` 时额外设置 `Y2M_OFFLINE_HH_HEAD_PITCH=1`。它仅在内存里将 `head_joint2` 旋转轴翻转、范围改为 `0～+25°`，使正角度在模型中对应低头。默认不启用，不改原始 URDF 或在线 RViz/MoveIt，也不修正或验证实机零位。

## 资料和待接入接口

### 机载 MoveIt 的本机 RViz

先加载 `/opt/ros/humble/setup.bash` 和 `/home/pan/Tianlian/fd_ws/rviz_install/local_setup.bash`（后者只安装厂家的 `tl_robot_description` 网格，不启动驱动）。在当前工作区运行：

```bash
ROS_DOMAIN_ID=25 ROS_LOCALHOST_ONLY=0 rviz2 -d tools/y2m_live_preview.rviz
```

另一个终端可用同样的 ROS 环境运行 `ROS_DOMAIN_ID=25 ROS_LOCALHOST_ONLY=0 /usr/bin/python3 -B tools/preview_y2m_live.py`。脚本调用机载规划服务，结果只发布到 RViz 预览话题，不发送执行目标。

`tools/y2m_LIVE_EXECUTE.rviz` 是另一个独立配置，连接机载 MoveIt，可对真机发出命令。默认左臂组 `armleft_group`，速度和加速度缩放均为 `0.05`；启动时没有待执行轨迹。首次规划请独立点 `Plan` 并核对整段路径。模型未包含现场障碍物，规划成功不替代现场净空、控制权、限位和急停确认。尚未验证实机执行。

在同样环境中加载本机 RViz 参数：使用厂家同款 KDL 来显示末端交互手柄，并明确默认选用 OMPL，不改机载 MoveIt 的默认值：

```bash
ROS_DOMAIN_ID=25 ROS_LOCALHOST_ONLY=0 rviz2 -d tools/y2m_LIVE_EXECUTE.rviz \
  --ros-args -r __node:=rviz_y2m_live_execute \
  --params-file tools/y2m_rviz_kinematics.yaml
```

`Query Goal State` 已开启，`Query Start State` 保持关闭。选择工具栏 `Interact` 拖动目标手柄时只改变规划目标，不发送执行命令。在 `Context` 页可以核对 `Planning Library` 为 `ompl`。当前机载模型与头部第 2 轴反馈范围不一致；在该问题确认前，只做 `Plan`，不执行预览结果。

右臂工位专用入口：`bash tools/open_y2m_right_rviz.sh`。默认加载右臂组、OMPL、本机约束库地址，关闭 `Use Cartesian Path` 和 `Replanning`。原生 Humble RViz 不保存数据库连接或约束选中状态；每次打开后仍须 `Context → Connect`，再到 `Planning → Path Constraints` 选择 `Y2M right wrist - above and inward`。显示 `None` 就没有右腕边界约束。

- 厂家模型来源：共享盘 `Y1,Y2-M复合机器人urdf和step文件/y2_m_ds_705vg_description-URDF.zip`。ZIP CRC 通过；未找到发布方校验清单，本机 SHA-256 `2f8b33e2b0f7b27c835b5c3652d37b32f1061bb8d9ef70c4abb1e66e2ef778e6` 只用于定位文件。未运行厂家包自带的 launch。
- 共享盘《天链机器人ROS2接口参考手册（客户对接版）V1.0》第 3、9 章有轨迹 Action 和夹爪命令/反馈，但目录内未找到这台目标机的真实 launch、控制器配置或 `fd_msgs` 工程。手册的 `ArmFollowTrajectory` 与 K1 的 `FollowJointTrajectory` 类型不同且会重新插值，夹爪命令转发结果也不代表夹持成功。
- 下一步以现场配置为准确认三件事：轨迹执行与取消、关节反馈名称与来源、左夹爪如何确认抓稳。再把这些接入当前 K1 业务，并按现场标定建立 TCP、治具和出料位；不启动 K1 SDK，不虚构反馈。
