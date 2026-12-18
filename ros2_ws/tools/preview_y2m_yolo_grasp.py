"""Offline YOLO -> board-plane localization -> calibrated wrist target preview.

No ROS clients, publishers, controllers, or hardware access are used.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[2]
for package in ("k1_perception", "k1_assembly"):
    sys.path.insert(0, str(ROOT / "ros2_ws/src" / package))

from k1_perception.projection_geometry import rigid
from k1_perception.yolo_pose_backend import PoseWorker, project_detections


def transform(value, label):
    matrix = np.asarray(value, dtype=float)
    if not rigid(matrix):
        raise ValueError(f"{label}: expected a finite rigid 4x4 transform in metres")
    return matrix


def settings(weights_sha256="offline_detection_replay"):
    return dict(
        yolo_image_size=[640, 480],
        yolo_classes={"0": "workpiece_a", "1": "workpiece_b"},
        yolo_confidence=.5,
        yolo_keypoint_confidence=.7,
        yolo_min_axis_px=12.,
        yolo_box_margin_px=5.,
        yolo_weights_sha256=weights_sha256,
    )


def pose(matrix):
    return dict(
        xyz_m=matrix[:3, 3].tolist(),
        quaternion_xyzw=Rotation.from_matrix(matrix[:3, :3]).as_quat().tolist(),
    )


def build_preview(detections, image_shape, K, D, T_board_camera_m, plane_z_m,
                  robot_calibration=None, roi_xywh=None):
    """Project to a horizontal board plane; never infer missing robot calibration."""
    if not math.isfinite(plane_z_m):
        raise ValueError("plane_z_m must be finite")
    camera = transform(T_board_camera_m, "T_board_camera_m").copy()
    K, D = np.asarray(K, float), np.asarray(D, float)
    if (K.shape != (3, 3) or not np.isfinite(K).all()
            or K[0, 0] <= 0 or K[1, 1] <= 0 or abs(K[2, 2] - 1) > 1e-8
            or not np.isfinite(D).all() or D.size not in (4, 5, 8, 12, 14)):
        raise ValueError("Invalid camera intrinsics or distortion")
    camera[:3, 3] *= 1000.
    roi = [0, 0, 640, 480] if roi_xywh is None else list(roi_xywh)
    if (len(roi) != 4 or not all(math.isfinite(v) for v in roi)
            or min(roi[:2]) < 0 or min(roi[2:]) <= 0
            or roi[0] + roi[2] > 640 or roi[1] + roi[3] > 480):
        raise ValueError("Invalid ROI: expected x,y,width,height inside 640x480")
    cfg = dict(roi_xywh=roi,
               localization=dict(mode="known_plane", world_surface_z_mm=plane_z_m * 1000.))
    instances = project_detections(detections, image_shape, settings(), cfg, K, D, camera)
    selected = [row for row in instances if row["class_name"] == "workpiece_b"]
    if len(selected) != 1:
        raise ValueError(f"Need exactly one approved workpiece_b; found {len(selected)}")
    observation = selected[0]
    result = dict(
        preview_only=True,
        execution_allowed=False,
        roi_xywh=roi,
        localization=dict(
            frame_id="y2m_board",
            position_m=(np.array(observation["position_base_mm"]) / 1000.).tolist(),
            yaw_deg=observation["yaw_base_deg"],
            keypoints_m={key: (np.array(value) / 1000.).tolist()
                         for key, value in observation["keypoints_base_mm"].items()},
            keypoint_order=["grasp", "wide", "narrow"],
            confidence=observation["confidence"],
            reference_pixel=observation["reference_pixel"],
            plane_z_m=plane_z_m,
            method="known_plane_not_unconstrained_6d_pose",
        ),
        assumptions=[
            "All three labelled keypoints are projected onto the same supplied height plane.",
            "The narrow-to-wide direction defines board yaw; tool orientation needs calibration.",
        ],
        blockers=[],
        robot_targets=None,
        approach_route=None,
    )
    cal = robot_calibration or {}
    for key, expected in (("reference_frame", "y2m_board"), ("target_frame", "base_link"),
                          ("target_link", "right_tl_robot_link7")):
        if key in cal and cal[key] != expected:
            raise ValueError(f"{key}: expected {expected}")
    matrices = {}
    for name in ("T_base_board_m", "T_wrist_tcp_m"):
        if cal.get(name) is None:
            result["blockers"].append(f"missing:{name}")
        else:
            matrices[name] = transform(cal[name], name)
    q0 = cal.get("tcp_orientation_board_xyzw_at_zero_yaw")
    if q0 is None:
        result["blockers"].append("missing:tcp_orientation_board_xyzw_at_zero_yaw")
    else:
        q0 = np.asarray(q0, float)
        if q0.shape != (4,) or not np.isfinite(q0).all() or abs(np.linalg.norm(q0) - 1) > .001:
            raise ValueError("Invalid unit TCP orientation quaternion")
    clearance = cal.get("pregrasp_clearance_m")
    if clearance is None:
        result["blockers"].append("missing:pregrasp_clearance_m")
    elif not math.isfinite(clearance) or clearance <= 0:
        raise ValueError("pregrasp_clearance_m must be finite and positive")
    if not isinstance(cal.get("calibration_id"), str) or not cal["calibration_id"].strip():
        result["blockers"].append("missing:calibration_id")
    for key in ("base_board", "wrist_tcp", "grasp_orientation", "keypoint_plane"):
        if cal.get("verification", {}).get(key) is not True:
            result["blockers"].append(f"unverified:{key}")
    if cal.get("verification", {}).get("keypoint_plane") is True:
        height = cal.get("keypoint_plane_z_m")
        if height is None or not math.isfinite(height) or abs(height - plane_z_m) > 1e-9:
            raise ValueError("Verified keypoint_plane_z_m differs from projection plane")
    if result["blockers"]:
        return result
    board_tcp = np.eye(4)
    board_tcp[:3, :3] = (
        Rotation.from_euler("z", observation["yaw_base_deg"], degrees=True).as_matrix()
        @ Rotation.from_quat(q0).as_matrix()
    )
    board_tcp[:3, 3] = result["localization"]["position_m"]
    base_board = matrices["T_base_board_m"]
    tcp_wrist = np.linalg.inv(matrices["T_wrist_tcp_m"])
    grasp = base_board @ board_tcp @ tcp_wrist
    board_tcp[2, 3] += clearance
    pregrasp = base_board @ board_tcp @ tcp_wrist
    result["robot_targets"] = dict(grasp=pose(grasp), pregrasp=pose(pregrasp))
    result["calibration_id"] = cal["calibration_id"]
    result["target_frame"] = "base_link"
    result["target_link"] = "right_tl_robot_link7"
    result["requires_scene_and_path_validation"] = True
    result["approach_route"] = dict(
        preview_only=True, frame="base_link", target_link="right_tl_robot_link7",
        operations=dict(load=[
            dict(name="vision_pregrasp", planner="OMPL", phase="free", blend_m=0.,
                 **pose(pregrasp)),
            dict(name="vision_grasp", planner="LIN", phase="guarded", blend_m=0.,
                 **pose(grasp)),
        ]),
    )
    return result


def board_pose(image, image_path, observation_path, K, D):
    """Refit this image, using the recorded A/B/C/D pixels to fix board ordering."""
    source = json.loads(observation_path.read_text())
    if image_path.resolve().parent != observation_path.resolve().parent:
        raise ValueError("Board observation and its original image must share a directory")
    matches = [row for row in source["frames"] if row["image"] == image_path.name]
    if len(matches) != 1 or source["board_inner_corners"] != [7, 10]:
        raise ValueError("Need the matching full 7x10 board observation")
    row = matches[0]
    expected = np.array([row["corners_px"][key] for key in "ABCD"])
    found, pixels = cv2.findChessboardCornersSB(
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (7, 10),
        cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY,
    )
    if not found:
        raise ValueError("The full recorded board is not visible in this image")
    grid = pixels.reshape(10, 7, 2)
    candidates = [grid, grid[::-1], grid[:, ::-1], grid[::-1, ::-1]]

    def corner_error(candidate):
        return np.linalg.norm(candidate[[0, 0, -1, -1], [0, -1, 0, -1]] - expected, axis=1)

    grid = min(candidates, key=lambda candidate: np.max(corner_error(candidate)))
    if np.max(corner_error(grid)) > 3.:
        raise ValueError("Image board corners differ from the recorded observation")
    square = float(source["square_size_mm"]) / 1000.
    if not math.isfinite(square) or square <= 0:
        raise ValueError("Invalid board square size")
    object_points = np.array([[x * square, y * square, 0.] for y in range(10) for x in range(7)])
    points = grid.reshape(-1, 1, 2)
    ok, rvec, tvec = cv2.solvePnP(object_points, points, K, D)
    if not ok:
        raise ValueError("Board PnP failed")
    camera_board = np.eye(4)
    camera_board[:3, :3] = cv2.Rodrigues(rvec)[0]
    camera_board[:3, 3] = tvec.ravel()
    if np.min((object_points @ camera_board[:3, :3].T + tvec.ravel())[:, 2]) <= 0:
        raise ValueError("Board PnP is behind camera")
    reprojected = cv2.projectPoints(object_points, rvec, tvec, K, D)[0]
    rms = float(np.sqrt(np.mean(np.sum((points - reprojected) ** 2, axis=2))))
    if rms > 1.:
        raise ValueError(f"Board reprojection RMS too large: {rms:.3f} px")
    return np.linalg.inv(camera_board), dict(
        frame_id="y2m_board", origin="A", x_axis="A_to_B", y_axis="A_to_C",
        z_axis="away_from_table", square_size_m=square, reprojection_rms_px=rms,
    )


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def draw_preview(image, detections, report):
    overlay = image.copy()
    for detection in detections:
        if detection["class_id"] != 1:
            continue
        box = np.rint(detection["box"]).astype(int)
        cv2.rectangle(overlay, tuple(box[:2]), tuple(box[2:]), (100, 100, 255), 1)
        for index, pixel in enumerate(detection["keypoints"]):
            xy = tuple(np.rint(pixel).astype(int))
            cv2.circle(overlay, xy, 4, (0, 220, 255), 2)
            cv2.putText(overlay, ("G", "W", "N")[index], (xy[0] + 6, xy[1]),
                        cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 220, 255), 1)
    roi = report.get("roi_xywh")
    if roi:
        x, y, w, h = map(int, roi)
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 230, 100), 1)
    labels = ["OFFLINE ESTIMATE ONLY - NO MOTION"]
    if report.get("localization"):
        localization = report["localization"]
        mm = np.array(localization["position_m"]) * 1000.
        labels += [
            f"Board XYZ mm: {mm[0]:.1f}, {mm[1]:.1f}, {mm[2]:.1f}",
            f"Board yaw: {localization['yaw_deg']:.1f} deg; assumed plane",
        ]
    else:
        labels.append("LOCALIZATION REJECTED - inspect all detections")
    labels.append(f"Robot target: {'BLOCKED' if report['blockers'] else 'PREVIEW ONLY'}")
    cv2.rectangle(overlay, (0, 0), (640, 95), (20, 20, 20), -1)
    for i, text in enumerate(labels):
        cv2.putText(overlay, text, (10, 20 + i * 22), cv2.FONT_HERSHEY_SIMPLEX,
                    .47, (0, 220, 255), 1, cv2.LINE_AA)
    return overlay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--intrinsics", required=True, type=Path)
    parser.add_argument("--board-observation", required=True, type=Path)
    parser.add_argument("--plane-z-m", required=True, type=float,
                        help="Assumed common keypoint height over board, not ground/base height")
    parser.add_argument("--robot-calibration", type=Path)
    parser.add_argument("--roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"),
                        help="Explicit offline review ROI; not an approved production pickup area")
    parser.add_argument("--output", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--detections", type=Path, help="Replay a prior input_detection.json")
    source.add_argument("--weights", type=Path)
    parser.add_argument("--weights-sha256")
    parser.add_argument("--yolo-python", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    if args.weights and (not args.weights_sha256 or not args.yolo_python):
        parser.error("--weights requires --weights-sha256 and --yolo-python")
    image = cv2.imread(str(args.image))
    if image is None or image.shape[:2] != (480, 640):
        parser.error("Expected a readable original 640x480 head image")
    intrinsics = json.loads(args.intrinsics.read_text())
    K, D = np.array(intrinsics["camera_matrix"]), np.array(intrinsics["distortion"])
    camera, board = board_pose(image, args.image, args.board_observation, K, D)
    calibration = (json.loads(args.robot_calibration.read_text())
                   if args.robot_calibration else None)
    if args.detections:
        detection_input = json.loads(args.detections.read_text())
        if detection_input["image_sha256"] != sha256(args.image):
            parser.error("Saved detections belong to a different image")
        if detection_input.get("keypoint_order") != ["grasp", "wide", "narrow"]:
            parser.error("Unexpected saved keypoint order")
        detections = detection_input["detections"]
    else:
        args.output.mkdir(parents=True)
        worker_settings = settings(args.weights_sha256)
        worker_settings.update(
            yolo_weights=str(args.weights.resolve()),
            yolo_python=str(args.yolo_python.absolute()),
            yolo_config_dir=str(args.yolo_python.absolute().parents[1] / "config"),
            artifact_root=str(args.output),
        )
        worker = PoseWorker(worker_settings)
        try:
            detections = worker.predict(image, .5)
        finally:
            worker.close()
        detection_input = dict(
            image=str(args.image.resolve()), image_sha256=sha256(args.image),
            keypoint_order=["grasp", "wide", "narrow"],
            weights_sha256=args.weights_sha256, detections=detections,
        )
    args.output.mkdir(parents=True, exist_ok=True)

    def write_json(name, value):
        with (args.output / name).open("x") as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")

    write_json("input_detection.json", detection_input)
    rejected = False
    try:
        report = build_preview(
            detections, image.shape, K, D, camera, args.plane_z_m, calibration, args.roi,
        )
    except ValueError as error:
        rejected = True
        report = dict(
            preview_only=True, execution_allowed=False, localization=None,
            robot_targets=None, approach_route=None, blockers=[str(error)],
            roi_xywh=args.roi or [0, 0, 640, 480],
        )
    report.update(
        image=str(args.image.resolve()), image_sha256=sha256(args.image),
        intrinsics=str(args.intrinsics.resolve()), intrinsics_sha256=sha256(args.intrinsics),
        board_observation=str(args.board_observation.resolve()),
        board_observation_sha256=sha256(args.board_observation),
        board=board, T_board_camera_m=camera.tolist(),
        weights_sha256=detection_input["weights_sha256"],
    )
    if args.robot_calibration:
        report["robot_calibration"] = str(args.robot_calibration.resolve())
        report["robot_calibration_sha256"] = sha256(args.robot_calibration)
    write_json("preview.json", report)
    if report["approach_route"] is not None:
        write_json("approach_route.json", report["approach_route"])
    overlay = draw_preview(image, detections, report)
    if not cv2.imwrite(str(args.output / "preview.png"), overlay):
        raise RuntimeError("Could not save preview overlay")
    print(json.dumps(report, indent=2, allow_nan=False))
    if rejected:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
