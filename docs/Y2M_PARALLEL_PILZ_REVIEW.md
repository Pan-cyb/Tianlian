# 并行规划与 Pilz：待现场验收

2026-12-09，`/home/pan/Tianlian`。本轮未执行机器人、头部或夹爪动作。

后续更新：`233553`并行版至松爪程序完成20.645秒，首条运动指令10.713秒。
现又按用户要求在松爪之后追加`initialize`，回到治具右侧100mm；
两种模式都增加该末尾动作，独立初始化入口保留。
上件至松爪与末尾返回分开计时，旧基线20.179秒不含返回。
当前命令及94项测试状态以[操作说明](Y2M_LOADING_WORKFLOW.md)为准；
下文保留并行/Pilz初次交付时的证据。

## 先验收并行

初始化仍用原来的 `--initialize-only --execute`。工位准备沿用
[现有操作说明](Y2M_LOADING_WORKFLOW.md)，取料补偿和治具目标不变。

```bash
source /opt/ros/humble/setup.bash
ROS_DOMAIN_ID=25 ROS_LOCALHOST_ONLY=0 /usr/bin/python3 -B \
  /home/pan/Tianlian/ros2_ws/tools/run_y2m_loading.py --mode parallel --execute
```

串行对照改用 `--mode serial --execute`；不写 `--mode` 仍为串行。
两种模式均全自动一轮。并行仅把放料规划移到独立子进程，
与主进程的取料/闭爪重叠，不改规划算法、目标或运动倍率。

`wait_place`不是固定停顿：后台已完成便立即继续。执行前仍按原逻辑检查
真实起点、场景、夹爪和轨迹；规划失败不发后续命令，不自动松爪。
后台失败发生在取料动作执行中时，原执行器继续监控已发送动作，
主流程在下一阶段前停止；没有新增后台线程去取消硬件目标。

保留的无并行基线为 `215307` / `215353`，阶段时间19.216 / 21.142秒，
均值20.179秒。源码快照在
`outputs/y2m_serial_baseline_20261209/source.tar.gz`。
其本机SHA-256：
`4720bcb66fb93b03eb4342d75586cdd52c421e0b54b2d5a5f45e1962cca3be4b`。
这是快照标识，不是第三方真实性验证。

本轮实际子进程连接现有规划服务、从保存的抓取终点生成新放料计划成功，
子进程内部耗时约1.543秒，未执行取料或放料。
证据：`outputs/y2m_parallel_planning_check_20261209_2256/`。
更早的`2253`回放漏生成旧日志没有的预测终点文件，失败保留；
新流程会在`combine()`时生成该文件。
上述1.543秒不能直接当作并行实机节省时间。

验收后用实际目录替换下面的候选路径：

```bash
cd /home/pan/Tianlian
/usr/bin/python3 -B ros2_ws/tools/compare_y2m_loading_runs.py \
  --baseline outputs/y2m_loading_20261209_215353 \
  --run outputs/实际并行运行目录 \
  --output outputs/新的并行对照报告目录
```

比较器只把成功整轮纳入均值，同时保留失败计数。
后台规划耗时单列，不重复加到阶段总和；
`planning_pick_close_overlap_s`是实际时间区间交集。
`wall_cycle_s`另列整轮墙钟时间，旧日志没有该字段时为空。
上例固定单轮21.142秒作直接参照，两轮均值20.179秒仍保留作背景。

## Pilz 已完成真实保存路线的只规划对照

使用`215353`的完整机器人起点、治具上方点和落座点，加载与在线一致的
URDF/SRDF，在`domain 73 / localhost_only=1`隔离运行。
保留原来的两段：搬至上方100mm，再下降落座。
圆角仅在上方拐角使用5mm半径，不增加40mm处停点；
最后40mm检查为竖直进入且保持治具朝向，终点仍静止。
40mm是本次对照的几何检查区间，不是新增现场工艺参数。

最新证据：`outputs/y2m_pilz_place_review_20261209_2301/`。

| 同一 Pilz 配置 | 逐段停点 LIN | 圆角 LIN 序列 |
| --- | ---: | ---: |
| 速度/加速度缩放 | 0.1 / 0.1 | 0.1 / 0.1 |
| 计划运动时长 | 4.111807秒 | 3.944444秒 |
| 减少 |  | 0.167363秒，4.07% |
| 检查采样状态数 | 210 | 200 |

这是放料段、同参数的计划时长比较，不能与20.179秒整轮基线直接相减，
也不是并行收益或实机提速。当前执行入口尚未切换到Pilz。
缩放1.0的候选仍被Pilz关节动态限制拒绝（`2251/report.json`），
没有为得到结果放宽限值；0.1仅用于本次独立Pilz对照，
不改变串行/并行上件的原速配置。

最初的接缝错误来自隔离场景中的非臂关节与保存起点不同。
Pilz的IK会读取场景状态，因此除了请求起点，还必须同步隔离场景的完整机器人状态。
修正后接缝通过；KDL数值精度为`1e-8`。
此前带额外40mm停点的`2250`只是中间试验，最终对照以`2301`为准。
失败目录保留，未覆盖。

终端一：

```bash
cd /home/pan/Tianlian
source /opt/ros/humble/setup.bash
source ros2_ws/install/local_setup.bash
source fd_ws/rviz_install/local_setup.bash
ROS_DOMAIN_ID=73 ROS_LOCALHOST_ONLY=1 ros2 launch \
  ros2_ws/src/tianlian_y2m_moveit_config/launch/pilz_loading_review.launch.py
```

终端二，输出目录必须不存在：

```bash
cd /home/pan/Tianlian
source /opt/ros/humble/setup.bash
ROS_DOMAIN_ID=73 ROS_LOCALHOST_ONLY=1 /usr/bin/python3 -B \
  ros2_ws/tools/plan_y2m_pilz_place.py \
  --run outputs/y2m_loading_20261209_215353 \
  --output outputs/新的Pilz对照目录 \
  --velocity-scale .1 --acceleration-scale .1
```

工具只请求规划/模型状态验证；启动未加载执行Action能力。
使用模型碰撞场景，未加入实测工位和带件包络；
输出还需经过实际控制器路径检查与现场验收，不能直接当作可执行部署。
本机MoveIt停止时有已知析构段错误，规划成功与退出异常分开记录。

## 对 K1 原工程的意义

有意义，但当前很多“提速思路”在K1已经存在。
本轮仅审阅`/home/pan/k1_codex_ws/src_codex`，没有修改或启动原工程。

| 能力 | K1 当前源码 | 本次结果的用途 |
| --- | --- | --- |
| 执行中预规划 | `k1_assembly/k1_assembly/left_plans.py:59`，`ros_runtime.py:624` | 已有抬升时后台规划搬运及回程预取；天链实现不是K1新增算法 |
| 虚拟终点提前规划 | `k1_motion/k1_motion/planning_sandbox.py:54`，`k1_assembly/k1_assembly/regrasp.py:86` | 已有整条重抓路线预规划；可对普通取放的覆盖范围逐段分析 |
| 重定时与jerk处理 | `jaka_k1_planner/src/k1_trajectory_processor.cpp:201`，`README_QUICK.md:11` | 已有TOTG→Ruckig及最终样条检查，不必重复重做 |
| 自由空间圆角融合 | 原流程各动作保留独立静止边界，见`README_QUICK.md:11` | Pilz可作为独立几何候选，与当前时间处理管线比较；不能靠拼接抹掉接触边界 |
| 视觉稳定与移动复查 | `k1_perception/k1_perception/camera_node.py:231`，`k1_assembly/k1_assembly/workflows.py:176` | 已有多帧定位和执行前复查；天链单次冻结定位不应覆盖它 |
| 负载与接触阶段 | `left_plans.py:194`，`workflows.py:221,251,276` | 复用候选仍需重查当前场景/负载；不直接跨接触许可作用域合并 |

优先回馈K1的是：把实际等待与重叠时间记录清楚，找出剩余自由段零速接缝，
仅对这些接缝做Pilz与当前方案同条件比较。
K1的TCP、限值、负载、执行接口和互锁独立保留。
天链使用MoveIt执行Action，K1使用自身FollowJointTrajectory执行链，
不能复制天链的位姿和速度配置过去。
天链的32.12%历史改善、这次4.07%计划改善均不是K1收益。

## 验证与清理

```bash
source /opt/ros/humble/setup.bash
/usr/bin/python3 -B -m unittest discover -s /home/pan/Tianlian/tests -p 'test_y2m_*.py'
```

87项离线测试通过，含并行重叠/交接、子进程失败/超时清理、
串行基线顺序、预测终点、计时不重复相加及Pilz最终进入几何回归。
未安装软件或下载运行包。测试临时目录已清理；
保留源码快照、规划轨迹、成功/失败日志及原始实机证据。
本轮自有隔离规划服务在结束时停止。
