# 右臂手柄：分段基线与 Pilz 预览

2026-12-09更新：已增加真实保存上件路线的隔离Pilz对照，
两段LIN在上方拐角做5mm圆角、最终竖直落座，计划4.1118→3.9444秒；
复现命令与证据见[并行/Pilz验收说明](Y2M_PARALLEL_PILZ_REVIEW.md)。
下文合成路线保留为早期示例，不替代当前真实保存路线结果。

## 明天先看两条轨迹

这两个终端只运行本机回环网络中的规划和预览，不需要连机器人。默认执行被禁用，未加载任何控制器；RViz 配置只有轨迹显示，没有 `Execute` 按钮。

终端一：

```bash
cd ~/Tianlian/ros2_ws
source /opt/ros/humble/setup.bash
source install/local_setup.bash
export ROS_DOMAIN_ID=73 ROS_LOCALHOST_ONLY=1
ros2 launch tianlian_y2m_moveit_config compare_handle.launch.py \
  with_rviz:=true rviz_config:="$PWD/tools/y2m_handle_compare.rviz"
```

终端二：

```bash
cd ~/Tianlian/ros2_ws
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=73 ROS_LOCALHOST_ONLY=1
/usr/bin/python3 -B tools/compare_y2m_handle.py --smoke --hold
```

在 RViz 的 `Displays` 里分别勾选 `Baseline` 或 `Pilz` 看轨迹。终端会分别显示求规划的墙钟耗时 `plan_wall_s` 和计划轨迹时长 `motion_s`。按 `Ctrl+C` 退出。

已确认 RViz 订阅两条预览话题，隔离图没有 ROS Action。当前 MoveIt Humble 在部分 `Ctrl+C` 退出时会报析构段错误；这发生在服务已成功出轨迹之后，不是现场控制器报错。

## 两版怎么比

- **基线**：分段独立规划，每段到点停止。按现场确认的原阶段填入路径；支持 `LIN` 直线段、`PTP` 点到点或 `OMPL` 自由规划。没有从客户轨迹确认的路段不会由程序猜测。
- **Pilz**：不改同一轮对照的起始状态与终点，允许两个相邻的自由空间 `LIN` 段在中间点做圆滑过渡。`blend_m` 是米；接近、接触、抓放、退出等标作 `guarded` 的段前后不得混合。两版使用同样的速度和加速度缩放。需要真实开闭爪或确认工艺状态时，本工具仅预览相关运动段，不发夹爪或互锁命令。
- **验证**：真实 MoveIt Humble 服务在合成「抬升、横移、下降」上返回基线 `3.214 s`、Pilz `2.969 s` 的计划时长。`7 mm` 只用于这个示例的中间点，不是现场建议值。桌、治具、夹指实际张开形状和带件模型未加入本地场景，这不是碰撞、实机或节拍验收。

## 换成现场数据前

1. 以客户实际轨迹或视频定上件、下件动作顺序，按[路点模板](../ros2_ws/tools/y2m_handle_route.template.json)填写经过核对的末端连杆位姿。另提供同一配置下完整的 17 个规划模型活动关节起始角或位移字典，弧度/米。模板里的空值和阶段名不是可用的现场路线。
2. 当前 `145 mm` 只是实测法兰到夹指前端 P 的轴向估值，模型 `144 mm` 是到夹爪底座坐标系的分量。两者不自动等同。先用已有静态观测做核对；相机到 `base_link` 和实际夹持 TCP 未验证前，不把 YOLO 像素或 P 的棋盘坐标用作路点。正式现场预览还要加入工位与带件碰撞体并复核。
3. 每次预览一个运动阶段组，可传 `--route /path/to/route.json --start-joints /path/to/joints.json --operation load`（或 `unload`）。为比较连续化，才对已确认的自由空间中间点填非零 `blend_m`；所有未验证点保留 `0`。可附 `--report /path/to/new-report.json`，不可覆盖已有文件。该命令仍然只规划，且不自动连机载 MoveIt。

## 头部取景初始化

机载机器人服务启动时头部仍会回中。因此任务入口在开始采图前调用 `initialize_y2m_head.ensure_head(node)`，只有 `+25°` 状态稳定且收到了新头部帧才继续；超时抛 `RuntimeError`，上层保持停止。该 helper 不修改启动服务或持久机载配置，只在当前角度不对时给厂家上头话题发一次绝对目标。

工作日先做只读检查：

```bash
cd ~/Tianlian/ros2_ws
source /opt/ros/humble/setup.bash
ROS_DOMAIN_ID=25 ROS_LOCALHOST_ONLY=0 /usr/bin/python3 -B tools/initialize_y2m_head.py --check-only
```

任务入口示例，调用成功前不要启动工位识别：

```python
import rclpy
from initialize_y2m_head import ensure_head

rclpy.init()
node = rclpy.create_node("handle_workcell_entry")
try:
    head_state = ensure_head(node)
    # Only continue to camera perception after ensure_head returns.
finally:
    node.destroy_node()
    rclpy.shutdown()
```

首次受控进入可单独运行命令模式。它可能让头部动到 +25°，运行前确认机器人静止、头部净空且无人触碰运动部件：

```bash
ROS_DOMAIN_ID=25 ROS_LOCALHOST_ONLY=0 /usr/bin/python3 -B tools/initialize_y2m_head.py
```

厂家 HH 后端在 `head_pos_simulate=true` 时，`/fd_robot/head/current_pose` 可根据命令估算，不是独立的位置传感器。因此算法判稳和图像新鲜度只能作为软件门槛，首次物理确认仍看相机画面；后续上线需在应用里保留人的启动/工位确认。
