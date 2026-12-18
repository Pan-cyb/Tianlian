# Y2-M：YOLO 到抓取目标的离线预览

2026-12-09，上海时间。取料主线仍是 YOLO 动态定位，不改成固定取料点。本工具不导入 ROS，不采图、不发布目标、不发送夹爪或机械臂指令。

## 运行入口

从 `/home/pan/Tianlian` 运行，使用已经保存的原图、内参和同帧棋盘观测。以下 ROI 是人工查看这张历史图片后选定的**离线诊断区域**，不是现场已批准的取料区。`0.120 m` 是此前尺测夹持区中心高度的试算值，并未确认三个标注关键点都位于这一高度。

```bash
/usr/bin/python3 -B ros2_ws/tools/preview_y2m_yolo_grasp.py \
  --image outputs/y2m_fixture_board_capture_20261208/head_01.png \
  --intrinsics outputs/y2m_chessboard_25mm_pnp_20261208/probe.json \
  --board-observation outputs/y2m_fixture_board_capture_20261208/board_fixture_probe.json \
  --plane-z-m 0.120 \
  --robot-calibration ros2_ws/tools/y2m_yolo_grasp_calibration.template.json \
  --detections outputs/y2m_yolo_grasp_preview_20261209_run2/input_detection.json \
  --roi 40 100 160 180 \
  --output outputs/y2m_yolo_grasp_replay_new
```

输出目录必须不存在。也可以去掉 `--detections`，改用以下参数重新运行原有推理 worker；模型 SHA-256 与先前保存的微调权重记录核对，不下载或训练模型：

```text
--weights outputs/y2m_b_pose_pilot_20261208_run2/train/weights/best.pt
--weights-sha256 eeaa3ac6211b0e83e3c372b3f57be97b71fe53146d547234039b29849f3814cd
--yolo-python outputs/y2m_yolo_runtime/bin/python
```

输出文件：

| 文件 | 含义 |
| --- | --- |
| `input_detection.json` | 原始所有检测、关键点顺序、图片与权重的 SHA-256。重放拒绝不同图片或错误关键点顺序。 |
| `preview.json` | 棋盘坐标估值、共同高度平面的假设、缺项、同帧棋盘拟合和输入来源。 |
| `preview.png` | 所有 B 检测均保留，绿色框是显式 ROI；图上标注不执行和机器人目标是否被拦截。 |
| `approach_route.json` | 仅在标定项完整且已记录独立核对后生成；是只规划输入，不是执行许可。 |

目标筛选或投影几何错误会保存拒绝报告和叠图，退出码为 `2`；原图、棋盘或检测来源的前置检查不通过则直接停止，不写预览。能在棋盘中定位、但机器人标定缺失时，退出码为 `0`，**仍没有机器人目标**；必须查看 `blockers`、`robot_targets`，不能仅凭退出码推进工序。所有输出的 `execution_allowed` 始终是 `false`。

## 本次实际结果

- 原图为 `y2m_fixture_board_capture_20261208/head_01.png`，在原图上重新识别 70 个棋盘内角点并拟合 PnP；记录的 A/B/C/D 用于校对角点排序，重投影 RMS 约 `0.557 px`。棋盘位置没有从另一次摆位套用。
- 原微调模型、框阈值 `0.50` 和关键点阈值 `0.70` 下，手柄的框置信度约 `0.998`，棋盘的一块区域也报 B，约 `0.534`。全图因此拒绝定位，见[全图报告](../outputs/y2m_yolo_grasp_preview_20261209_full_image/preview.json)和[叠图](../outputs/y2m_yolo_grasp_preview_20261209_full_image/preview.png)。这补充了此前空桌测试未覆盖的棋盘误报场景。
- 显式限定上述诊断 ROI 后，手柄在棋盘 A 原点、A→B 为 +X、A→C 为 +Y、离桌向上为 +Z 的估计约为 `(-211, 406, 120) mm`，窄端指向宽端的平面角约 `-54.3°`。见[ROI 报告](../outputs/y2m_yolo_grasp_preview_20261209_pickup_roi/preview.json)和[叠图](../outputs/y2m_yolo_grasp_preview_20261209_pickup_roi/preview.png)。此位置在棋盘实体之外，属于平面外推；未量化独立位置或角度误差。
- 上述数字依赖“三个关键点共同位于桌上 `120 mm` 平面”的假设，既不是完整 6D 位姿，也不是 `base_link` 目标或抓取精度。ROI 只是验证转换链路，不能把这次结果当成全图识别通过。
- 当前实际运行的 `robot_targets` 和 `approach_route` 均为 `null`；没有请求 MoveIt 规划、生成现场执行轨迹或控制机器人。

## 机器人目标接口

标定入口为 [JSON 模板](../ros2_ws/tools/y2m_yolo_grasp_calibration.template.json)，未确认项保留 `null` 或 `false`，不要直接改标志绕过核对。

| 字段 | 需要确认的实际含义 |
| --- | --- |
| `T_base_board_m` | 当前棋盘 A/B/C 坐标系到 `base_link` 的刚体变换；不是棋盘到相机的 PnP。棋盘、底盘或机身姿态改变后重新核对。 |
| `T_wrist_tcp_m` | 实际抓住 B 时的 TCP 到 `right_tl_robot_link7` 的刚体变换；不是夹指观测点 P、URDF 夹爪底座或单个轴向长度。 |
| `tcp_orientation_board_xyzw_at_zero_yaw` | 物体窄端到宽端沿棋盘 +X 时，TCP 的抓取朝向；明确夹爪轴与物体方向的关系。 |
| `keypoint_plane_z_m` | 三个视觉标注点实际适用的共同高度平面；不能直接用桌面高度，也不能自动把夹持区中心高度当成所有关键点高度。 |
| `pregrasp_clearance_m` | 由工位几何确认的接近距离，沿棋盘 +Z；不是复用示例中的抬升量。 |
| `verification`、`calibration_id` | 对上述几何进行独立核对后的记录与标识。软件标志本身不构成标定正确或运动安全的证明。 |

所有变换 `T_A_B` 将 B 中的坐标转换到 A，平移单位为米，四元数顺序为 XYZW：

```text
R_board_tcp = Rz(detected_yaw) * R_tcp_at_zero_yaw
T_base_wrist = T_base_board * T_board_tcp * inverse(T_wrist_tcp)
```

接近点先在 TCP 上沿棋盘 +Z 偏移，再换算腕部，避免直接沿错误的腕部轴补偿工具长度。当前只有合成数据验证了这条完整变换链。

标定齐全后，导出的 `approach_route.json` 可交给现有 `compare_y2m_handle.py --route ... --operation load --start-joints ... --variant baseline`，仍只连接本机隔离规划环境。首段到接近点使用 OMPL，第二段直线下降、零混合；不闭爪、不抬件，也不代表上下件整工序。使用前还要补完整模型起始关节、工位/带件碰撞体和路径核对，见[只规划入口](Y2M_HANDLE_PILZ.md)。

## 验证与下一步

2026-12-09：17 项 Y2-M 单测通过，其中新增 8 项覆盖米/毫米、朝向、旋转工具偏置的逆变换、接近方向、未确认标定拦截、ROI、多目标及非有限输入。真实权重在保存图上完成推理，重放验证全图拒绝和 ROI 棋盘定位；合成标定导出的两段路线被现有路线读取器正确接受，未建立 ROS 图。初次运行的推理启动日志曾干扰 JSON 协议，已将 worker 导入期消息重定向到 stderr，并在全新临时设置目录中验证首启握手和推理通过；保留[失败说明](../outputs/y2m_yolo_grasp_preview_20261209/FAILURE.md)。

下一步不是重新训练或改固定取料点，而是核对当前棋盘到底盘的关系和真实工具抓取几何，再用独立参考点检查误差。已有单个 P 点和 `145 mm` 轴向估值不同时解出这两部分。任何新现场采图、示教或试抓须另外确认范围；本次只读取本地文件，没有设备 I/O。

## 后续现场只读复查（2026-12-09）

- 用户移走标定纸后，15:28 起只读采集三张新图，以相同微调权重、框阈值 `0.50`、关键点阈值 `0.70` 做全画面推理。3/3 帧均只有一个 B，框置信度约 `0.9995`，三个关键点分数均超过 `0.96`。见[新帧和检测记录](../outputs/y2m_board_removed_check_20261209_152826/detections.json)。这次没有棋盘误报，不代表关键点毫米误差、其他布局或机器人目标已验证；未采用旧棋盘位姿生成新目标。
- 用户随后明确允许只读检查 TF、关节和相机状态。约 10 秒窗口收到 2375 条驱动双臂关节反馈、899 条模型关节状态、198 条头部角度状态；双臂最大关节峰峰值约 `0.019°`，头部俯仰上报约 `25°`、窗口内峰峰值约 `0.4°`。该头部状态此前已知可能来自估算，不能当作独立角度测量。[原始快照](../outputs/y2m_readonly_tf_check_20261209_153741/snapshot.json)保留各关节和时间戳。
- 图像与内参帧名仍为 `camera_rgb`，内参与先前记录一致。第一次直接查询最新图像时间戳时，模型 TF 落后约 `21 ms`；另取一张新图并继续接收 TF 后，`base_link <- camera_link` 和 `base_link <- right_tl_robot_link7` 均在**图像同一时间戳**查询成功，`camera_rgb` 依旧不存在。因此要区分可等待解决的缓冲时序与真正缺失的坐标连接，见[同帧复查](../outputs/y2m_readonly_tf_check_20261209_153741/camera_frame_audit.json)。
- 从在线 `robot_state_publisher` 与 `move_group` 读回的展开 URDF SHA-256 一致，均为 `9b1946de76396a29a7f43068e93788a80eaa736f5f438e3df21b67147dd9ffd2`。仅有 `camera_link`、`left_camera_link`、`right_camera_link`，没有 RGB/光学坐标连杆。头部俯仰仍使用已部署的正轴、`0～+25°` 模型；本轮未修改模型或参数。
- 三路彩色 `CameraInfo` 各收到 114/115 条，头部、左腕、右腕的 `frame_id` **均为 `camera_rgb`**，见[分相机帧名记录](../outputs/y2m_readonly_tf_check_20261209_153741/camera_frame_names.json)。不能简单发布一个头部 `base_link -> camera_rgb` 就当成三台相机的外参；后续应用要按话题明确相机身份，并独立确认各自的光学安装变换。
- 相机发布节点为 `/fd_cameras_hub`；其本次可读 ROS 参数没有外参或光学 TF 配置项。本地相机资源说明给出了数据话题和图像坐标语义，但对应 hub 主 `.cpp` 实现未随本地源码副本提供，未据此猜测光学轴或位移。本次未改相机参数、申请深度租约、发布 TF、请求规划或发送运动/夹爪命令。

下一步可在机器人保持静止的条件下，临时把棋盘平放回头部相机完整可见的桌面区域，采集同帧棋盘、内参与模型相机 TF，先核对模型相机方向与棋盘平面的关系。该检查不自动建立棋盘到底盘的实测位姿，也不替代实际夹持 TCP 标定；取料阶段再移走棋盘即可。
