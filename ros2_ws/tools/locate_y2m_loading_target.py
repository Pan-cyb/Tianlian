"""Freeze one head-camera B target before approach occludes the workpiece."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from preview_y2m_yolo_grasp import PoseWorker, project_detections, settings, sha256
from run_y2m_loading import read, resolved, save
from plan_y2m_hover_trial import horizontal_wrist_rotation
from y2m_body_tolerances import nonmoving_joint_tolerance


def project(detections, K, D, camera, plane_z):
    camera = np.asarray(camera, float).copy()
    camera[:3, 3] *= 1000.
    rows = project_detections(
        detections, (480, 640, 3), settings(),
        dict(roi_xywh=[0, 0, 640, 480],
             localization=dict(mode="known_plane", world_surface_z_mm=plane_z*1000.)),
        np.asarray(K, float).reshape(3, 3), np.asarray(D, float), camera,
    )
    selected = [row for row in rows if row["class_name"] == "workpiece_b"]
    if len(selected) != 1:
        raise ValueError(f"Expected exactly one valid B; got {len(selected)}")
    return selected[0]


def frozen_target(detections, K, D, config):
    candidate = read(resolved(config, "camera_candidate"))["result"]["T_base_camera_m"]
    current = project(detections, K, D, candidate, config["plane_z_m"])
    reference = read(resolved(config, "reference_target"))
    source = read(resolved(config, "vision_reference"))["frames"][0]
    previous = project(reference["detections"], source["K"], source["D"],
                       candidate, config["plane_z_m"])
    point = np.asarray(current["position_base_mm"])/1000.
    delta_xy = float(np.linalg.norm(point[:2]-np.asarray(reference["vision_point_m"])[:2]))
    delta_yaw = (current["yaw_base_deg"]-previous["yaw_base_deg"]+180.) % 360.-180.
    # Rotate in base coordinates so the wrist-to-workpiece orientation stays
    # the same as the successful pick; the taught fixture orientation remains valid.
    orientation = (Rotation.from_euler("z", delta_yaw, degrees=True) *
                   Rotation.from_quat(reference["quaternion_xyzw"]))
    orientation = Rotation.from_matrix(horizontal_wrist_rotation(orientation.as_matrix()))
    forward_offset = float(config.get("pick_forward_offset_m", 0.))
    if not math.isfinite(forward_offset):
        raise ValueError("pick_forward_offset_m must be finite")
    # Wrist +Z points along the fingers; apply only to the pickup target.
    pickup_offset = orientation.apply([0., 0., forward_offset])
    grasp = point + pickup_offset
    return dict(target_frozen=True, frame_id="base_link", vision_point_m=point.tolist(),
                grasp_reference_m=grasp.tolist(),
                pick_forward_offset_m=forward_offset,
                pick_offset_base_m=pickup_offset.tolist(),
                hover_reference_m=(grasp+[0., 0., config["hover_clearance_m"]]).tolist(),
                hover_orientation_xyzw=orientation.as_quat().tolist(),
                hover_is_horizontal=True,
                yaw_base_deg=current["yaw_base_deg"], reference_yaw_delta_deg=delta_yaw,
                applied_grasp_yaw_delta_deg=delta_yaw,
                reference_xy_delta_m=delta_xy, observation=current,
                method="candidate_camera_empirical_plane_yolo_relative_grasp_heading",
                full_6d_pose_calibrated=False, reacquire_during_approach=False)


def capture(output, config):
    import rclpy
    from cv_bridge import CvBridge
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image, CameraInfo, JointState
    from initialize_y2m_head import ensure_head

    rclpy.init()
    node = rclpy.create_node("y2m_loading_snapshot", enable_rosout=False,
                             start_parameter_services=False)
    bridge = CvBridge()
    images, infos = {}, {}
    joints = {}
    started = time.time_ns()

    def stamp(msg):
        return msg.header.stamp.sec*10**9+msg.header.stamp.nanosec

    def fresh(msg):
        return started < stamp(msg) and abs(time.time_ns()-stamp(msg)) < 10**9

    def image(msg):
        if fresh(msg) and (msg.width, msg.height) == (640, 480):
            images[stamp(msg)] = msg
            if len(images) > 100:
                del images[min(images)]

    def info(msg):
        if fresh(msg) and (msg.width, msg.height) == (640, 480):
            infos[stamp(msg)] = msg
            if len(infos) > 100:
                del infos[min(infos)]

    def joint(msg):
        if fresh(msg) and len(msg.name) == len(msg.position):
            joints.update(stamp_ns=stamp(msg), values=dict(zip(msg.name, msg.position)))

    try:
        head = ensure_head(node)
        save(output / "head_init.json", head)
        node.create_subscription(Image, "/camera/camera_head/color/image_raw",
                                 image, qos_profile_sensor_data)
        node.create_subscription(CameraInfo, "/camera/camera_head/color/camera_info",
                                 info, qos_profile_sensor_data)
        node.create_subscription(JointState, "/joint_states", joint, qos_profile_sensor_data)
        end = time.monotonic()+12.
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=.05)
            common = sorted(images.keys() & infos.keys())
            if common and joints and abs(time.time_ns()-joints["stamp_ns"]) < 5e8:
                ns = common[-1]
                if abs(time.time_ns()-ns) > 5e8 or abs(ns-joints["stamp_ns"]) > 2e8:
                    continue
                reference = read(resolved(config, "vision_reference"))["latest_joints"]
                expected = dict(zip(reference["names"], reference["positions"]))
                for key in ("torso_lift_joint", "head_joint1", "head_joint2"):
                    tolerance = nonmoving_joint_tolerance(key)
                    if abs(joints["values"].get(key, math.inf)-expected[key]) > tolerance:
                        raise RuntimeError(f"Camera/body configuration changed: {key}")
                msg, intrinsics = images[ns], infos[ns]
                frame = bridge.imgmsg_to_cv2(msg, "bgr8")
                if not cv2.imwrite(str(output / "head.png"), frame):
                    raise RuntimeError("Cannot save original head image")
                snapshot = dict(image="head.png", stamp_ns=ns, topic=
                                "/camera/camera_head/color/image_raw",
                                K=list(intrinsics.k), D=list(intrinsics.d), joints=joints)
                save(output / "snapshot.json", snapshot)
                return frame, snapshot
        raise RuntimeError("No fresh matched image/intrinsics/body snapshot")
    finally:
        node.destroy_node()
        rclpy.shutdown()


def capture_and_detect(output, config):
    """Load CUDA while the main thread settles the head and captures a new frame."""
    cfg = settings(config["weights_sha256"])
    cfg.update(yolo_weights=str(resolved(config, "weights")),
               yolo_python=str(resolved(config, "yolo_python")),
               yolo_config_dir=str(resolved(config, "yolo_python").parent.parent / "config"),
               artifact_root=str(output))
    started = time.monotonic()
    timing = dict(started_monotonic_s=started, status="running")
    worker = None

    def load():
        begin = time.monotonic()
        instance = PoseWorker(cfg)
        return instance, begin, time.monotonic()

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="y2m_yolo_start") as pool:
        pending = pool.submit(load)
        try:
            capture_started = time.monotonic()
            image, snapshot = capture(output, config)
            capture_finished = time.monotonic()
            timing.update(capture_s=capture_finished-capture_started,
                          capture_started_monotonic_s=capture_started,
                          capture_finished_monotonic_s=capture_finished)
            waiting = time.monotonic()
            worker, load_started, load_finished = pending.result()
            timing.update(
                worker_ready_wait_s=time.monotonic()-waiting,
                worker_load_s=load_finished-load_started,
                worker_load_started_monotonic_s=load_started,
                worker_load_finished_monotonic_s=load_finished,
                load_capture_overlap_s=max(
                    0., min(load_finished, capture_finished)-max(load_started, capture_started)))
            inference_started = time.monotonic()
            detections = worker.predict(image, .5)
            timing.update(inference_s=time.monotonic()-inference_started, status="complete")
            return detections, snapshot
        except BaseException as error:
            timing.update(status="failed", error=str(error) or type(error).__name__)
            raise
        finally:
            # Capture can fail before model startup finishes. Still collect and
            # close its process, preserving the original capture exception.
            if worker is None:
                try:
                    worker, _, _ = pending.result()
                except BaseException:
                    pass
            try:
                if worker is not None:
                    worker.close()
            finally:
                timing.update(finished_monotonic_s=time.monotonic(),
                              elapsed_s=time.monotonic()-started)
                save(output / "timing.json", timing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--capture-authorized", action="store_true")
    args = parser.parse_args()
    if not args.capture_authorized:
        parser.error("Use the workflow entry to authorize capture and head initialization")
    import os
    if (os.getenv("ROS_DOMAIN_ID"), os.getenv("ROS_LOCALHOST_ONLY")) != ("25", "0"):
        parser.error("Expected authorized domain 25")
    config = read(args.config)
    args.output.mkdir(parents=True, exist_ok=False)
    detections, snapshot = capture_and_detect(args.output, config)
    save(args.output / "detections.json", dict(detections=detections,
                                               image_sha256=sha256(args.output / "head.png")))
    try:
        target = frozen_target(detections, snapshot["K"], snapshot["D"], config)
    except ValueError as error:
        save(args.output / "localization_error.json", dict(error=str(error)))
        raise
    target.update(image_stamp_ns=snapshot["stamp_ns"],
                  image_sha256=sha256(args.output / "head.png"),
                  camera_candidate_sha256=sha256(resolved(config, "camera_candidate")))
    save(args.output / "target.json", target)


if __name__ == "__main__":
    main()
