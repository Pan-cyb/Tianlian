# 天链双臂工作站：上下料复现与提速

**在 Y2-M 上复现并优化手柄取放流程。** 2026-12-11新增独立[双臂演示全流程](docs/Y2M_FULL_CYCLE.md)：右手上件、左手非接触下降/上升模拟、右手下件并放到治具右侧5cm。新路线只规划通过，未实机验收；不启动电批、不等于实际锁付。原右手上件入口和历史基线保留。客户 `k1_codex_ws.zip` 的源码供核实和复用，不照搬其关节/TCP/标定。详见[手柄上下件基线与提速对照](docs/Y2M_BASELINE.md)。

仓库现有的右臂取钉后至孔位上方 DMP Demo 是独立的早期离线实验，不是本次上下料复现的前置条件。它不执行机器人动作，也不控制电批。

## Y2-M ROS 2 工作区

目标型号已确认是 **Y2-M**。[ROS 2 工作区说明](ros2_ws/README.md)包含现有 K1 业务包的构建、Y2-M 模型和双臂几何规划的离线验证方法；现场通信与实机验证进展以[项目状态](docs/PROJECT_STATUS.md)为准，手柄业务和工位标定尚未完成。

桌面取料使用 YOLO 动态定位。[YOLO 抓取目标离线预览](docs/Y2M_VISION_GRASP.md)已接通保存图片中的关键点到棋盘平面估计；机器人坐标与夹持工具的现场标定仍待验证，当前不生成实际抓取目标或执行。

## 本机运行：右臂 DMP 离线样例

```bash
cd /home/pan/Tianlian
.venv/bin/python -B dmp_demo.py --duration-scale 0.70 --out outputs/synthetic_next
.venv/bin/python -B -m unittest discover -s tests -p test_offline.py -v
```

现成结果在 `outputs/synthetic/`：同速 DMP、压时 DMP、直接压时插值对照的 CSV、指标 JSON 和对比图。`0.70` 指目标时长乘数，不是速度比例或上机设置。位置/角度错误是与同相位参考的误差；TCP 速度和加速度是离散差分估计，不等于关节、电机或工艺限值。合成轨迹和 CSV 输出均不是控制器指令。脚本要求输出目录尚不存在，避免覆盖。

`.venv` 已配置，底层是系统 Python 3.10。需要在新机器重建时执行 `bash setup_offline.sh`；Ubuntu 22.04 环境需已有 `/usr/bin/python3.10`、Python 开发头、C/C++ 编译器、`uv` 和 `curl`。依赖轮子以 `requirements.lock` 内 PyPI 哈希校验；`movement_primitives` 源包先核对 PyPI 发布 SHA-256，再用已校验依赖离线构建并安装。ROS 工具用系统 Python，不混入 DMP 虚拟环境。

## 右臂 DMP 样例：导入已录数据

先在客户现有系统内录制一段已有可成功执行的轨迹，优先请客户直接导出已录 bag 或 CSV。只选自由空间、同一机械臂、同一固定参考系、两端近静止的一段，不跨夹具接触、取钉、下压或锁付。CSV 的时间单位为秒、位置单位为米，四元数为 XYZW，表头必须为 `t_s,x_m,y_m,z_m,qx,qy,qz,qw`。保留未裁剪原始包和采集元数据。若源是法兰而不是实际电批 TCP，需先由客户确认并转换，不直接当成 TCP。

下列仅为读取本地已保存包的示例；话题、坐标系和区间都是占位值，替换为样包证据。时间默认取消息 header；只有确认 header 不可用且接收时序质量足够时才显式改为 `--time-source bag`。转换不创建 ROS 节点、不访问网络。脚本在本机已验证 SQLite3；若客户交付 MCAP，需要另装对应 Humble 读插件或请其导出 CSV/SQLite3。

```bash
cd /home/pan/Tianlian
source /opt/ros/humble/setup.bash
ROS_LOCALHOST_ONLY=1 /usr/bin/python3 -B bag_to_pose_csv.py data/demo_bag \
  --storage sqlite3 --topic /recorded_pose --frame fixture --arm right \
  --start 1.00 --stop 3.40 --out outputs/bag_segment
.venv/bin/python -B dmp_demo.py --input outputs/bag_segment/pose.csv \
  --frame fixture --arm right --out outputs/recorded_demo
ROS_LOCALHOST_ONLY=1 /usr/bin/python3 -B -m unittest discover -s tests -p test_bag.py -v
```

时间区间相对于首条 pose，导出的段重新从 0 秒计。转换只接受固定 frame 的 `PoseStamped`，不做 TF/FK 或坐标修正；`source.json` 记录源包、话题、时基和裁剪位置。DMP 导入默认拒绝超过 100 ms 的间隔，用于防止把明显断帧误当连续轨迹，不代表 100 ms 足以满足现场要求。

## 现有流程节拍

用 [空白计时模板](docs/cycle_spans_template.csv) 按现有程序的时间戳填行，运行 `/usr/bin/python3 -B cycle_timing.py data/cycle_spans.csv`。同一循环用同一单调时钟和时间单位；每组 `variant,action,cycle_id` 必须有一条 `stage=cycle` 的总区间，且只有它填 `ok`、`failed` 或 `aborted`。分段可用 `vision`、`left_plan`、`left_move`、`fixture_wait`、`right_plan`、`right_move`、`feeder_wait`、`tighten`、`retract`、`unload`。同阶段多段相加，不得重叠；不同阶段允许并行，不把它们相加当总时长。报告成功循环中位数及最近秩 P95、分段覆盖数、全部尝试的结果与成功率。
