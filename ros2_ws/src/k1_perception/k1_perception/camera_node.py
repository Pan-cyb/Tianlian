"""Fresh, multi-frame YOLO/Tag observations for registry-selected workpieces."""

from collections import deque
import copy
import json
import threading
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import Image
from std_srvs.srv import Trigger
from k1_assembly_interfaces.msg import Observation
from k1_assembly_interfaces.srv import Observe
from k1_assembly.configuration import ConfigurationError, digest, read_json
from k1_assembly.checkpoint_runner import atomic_json
from k1_assembly.report_directory import ReportDirectory
from k1_assembly.node_configuration import load_node_configuration

from .fixture_localization import detect_fixture
from .yolo_pose_backend import PoseWorker, estimate_with_yolo


def stamp_seconds(stamp):
    return stamp.sec + stamp.nanosec / 1e9


class MainCameraNode(Node):
    def __init__(self):
        super().__init__("assembly_main_camera")
        self.configuration = load_node_configuration(self)
        self.station = self.configuration.station
        settings = copy.deepcopy(self.station["perception"])
        for key in ["yolo_weights", "yolo_python"]:
            settings[key] = str(self.configuration.data_path(settings[key]))
        settings["artifact_root"] = str(self.configuration.data_path("reports/perception"))
        settings["yolo_classes"] = {
            str(p["part"]["class_id"]): p["part"]["class_name"]
            for p in self.configuration.registry.values()
        }
        self.settings = settings
        self.K, self.D, self.C, self.calibration_id = self.load_calibration()
        self.worker = PoseWorker(self.settings)
        self.images = deque(maxlen=60)
        self.bridge = CvBridge()
        self.busy = threading.Lock()
        group = ReentrantCallbackGroup()
        self.create_subscription(
            Image,
            settings["image_topic"],
            self.images.append,
            qos_profile_sensor_data,
            callback_group=group,
        )
        self.create_service(
            Observe, "/assembly/main_camera/observe", self.observe, callback_group=group
        )
        self.create_service(
            Trigger, "/assembly/main_camera/status", self.status, callback_group=group
        )
        self.publisher = self.create_publisher(Observation, "/assembly/main_camera/observation", 10)

    def load_calibration(self):
        import hashlib

        calibration = self.configuration.data_path(
            self.station["perception"]["extrinsic_directory"]
        )
        meta = read_json(calibration / "extrinsic.json")
        raw = (calibration / "T_cam2base.npy").read_bytes()
        if hashlib.sha256(raw).hexdigest() != meta["matrix_sha256"]:
            raise ValueError("extrinsic calibration checksum mismatch")
        C = np.load(calibration / "T_cam2base.npy", allow_pickle=False)
        intrinsics = self.configuration.data_path(self.station["perception"]["intrinsics_file"])
        storage = cv2.FileStorage(str(intrinsics), cv2.FILE_STORAGE_READ)

        def field(*names):
            for name in names:
                value = storage.getNode(name)
                if not value.empty():
                    return value
            raise ValueError("missing calibrated intrinsic field: " + ",".join(names))

        K = field("camera_matrix", "cameraMatrix").mat()
        D = field("distortion_coefficients", "distCoeffs").mat().ravel()
        wh = [
            int(field("image_width", "imageWidth").real()),
            int(field("image_height", "imageHeight").real()),
        ]
        storage.release()
        used = np.load(calibration / "samples.npz", allow_pickle=False)
        if not np.array_equal(K, used["K"]) or not np.array_equal(D, used["D"].ravel()):
            raise ValueError("intrinsics differ from extrinsic calibration")
        if wh != self.settings["yolo_image_size"]:
            raise ValueError("configured image size differs from calibration")
        if (
            meta["base_frame"] != self.station["base_frame"]
            or meta["optical_frame"] != self.settings["optical_frame"]
        ):
            raise ValueError("calibration coordinate frames differ from station configuration")
        return K, D, C, meta["candidate_id"]

    def status(self, request, response):
        age = (
            None
            if not self.images
            else self.get_clock().now().nanoseconds / 1e9
            - stamp_seconds(self.images[-1].header.stamp)
        )
        response.success = (
            age is not None and -0.05 <= age <= 0.5 and self.worker.process.poll() is None
        )
        response.message = json.dumps(
            dict(
                last_image_age_s=age,
                fingerprint=self.configuration.fingerprint,
                workpieces=list(self.configuration.registry),
                units="mm",
            )
        )
        return response

    def estimate(self, image, kind, profile, roi):
        if kind == "workpiece":
            cfg = dict(
                localization=dict(
                    mode="known_plane",
                    world_surface_z_mm=self.station["table_z_mm"]
                    + profile["part"]["observation_height_mm"],
                ),
                roi_xywh=self.settings["roi_xywh"],
            )
            result, _ = estimate_with_yolo(
                image,
                self.worker,
                self.settings,
                cfg,
                self.K,
                self.D,
                self.C,
                roi,
                profile["part"]["class_name"],
            )
            return result
        tag = profile["fixture"]["tag"]
        result = detect_fixture(
            image,
            self.K,
            self.D,
            self.C,
            tag,
            self.station["table_z_mm"] + tag["height_above_table_mm"],
        )
        if not result["quality"]["passed"]:
            raise ValueError("Tag geometry checks failed: " + json.dumps(result["quality"]))
        # A decoded Tag with a downwards Y may have Z down. The fixture model is
        # horizontal and upright; preserve its fitted yaw, not its downward Z.
        yaw = np.radians(result["yaw_base_deg"])
        fixture = np.eye(4)
        fixture[:3, :3] = [
            [np.cos(yaw), -np.sin(yaw), 0.0],
            [np.sin(yaw), np.cos(yaw), 0.0],
            [0.0, 0.0, 1.0],
        ]
        fixture[:3, 3] = [*result["surface_center_mm"][:2], self.station["table_z_mm"]]
        result.update(T_base_fixture=fixture.tolist(), position_base_mm=fixture[:3, 3].tolist())
        return result

    def observe(self, request, response):
        if not self.busy.acquire(blocking=False):
            response.error_code = "BUSY"
            response.message = "camera observation already in progress"
            return response
        storage = None
        try:
            fields = request.target.split("/")
            kind = fields[1] if len(fields) == 2 else "invalid"
            storage = ReportDirectory(
                self.configuration.data_path("reports/perception"),
                "observe_" + kind, fields[0] or "unknown", "camera",
            )
            folder = storage.path
            if len(fields) != 2 or fields[1] not in ["workpiece", "fixture"]:
                raise ConfigurationError(
                    "BAD_TARGET", "target must be <workpiece ID>/workpiece or <ID>/fixture"
                )
            profile = self.configuration.workpiece(fields[0])
            frames = int(request.frames) or 5
            timeout = float(request.timeout_s) or 15.0
            if not 1 <= frames <= 15 or not 0 < timeout <= 30:
                raise ConfigurationError(
                    "BAD_REQUEST", "frames must be 1..15 and timeout 0..30 seconds"
                )
            roi = list(request.roi_xywh) if any(request.roi_xywh) else None
            start = self.get_clock().now().nanoseconds / 1e9
            deadline = time.monotonic() + timeout
            used = set()
            samples = []
            last_error = "no fresh RGB frames"
            while time.monotonic() < deadline:
                if not self.images:
                    time.sleep(0.02)
                    continue
                msg = self.images[-1]
                timestamp = stamp_seconds(msg.header.stamp)
                age = self.get_clock().now().nanoseconds / 1e9 - timestamp
                if timestamp in used or timestamp < start - 0.02 or not -0.05 <= age <= 0.5:
                    time.sleep(0.01)
                    continue
                used.add(timestamp)
                if (
                    msg.header.frame_id != self.settings["optical_frame"]
                    or [msg.width, msg.height] != self.settings["yolo_image_size"]
                ):
                    raise ValueError("camera frame or resolution differs from calibration")
                image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
                try:
                    result = self.estimate(image, fields[1], profile, roi)
                    result["image_stamp"] = timestamp
                    samples.append(result)
                    samples = samples[-frames:]
                    if len(samples) < frames:
                        continue
                    xy = np.array([item["position_base_mm"] for item in samples])
                    yaw = np.array([item["yaw_base_deg"] for item in samples])
                    spread = float(np.max(np.linalg.norm(xy - np.median(xy, axis=0), axis=1)))
                    angular = float(np.max(np.abs((yaw - yaw[-1] + 180) % 360 - 180)))
                    keypoint_spread = {}
                    if all("keypoints_base_mm" in item for item in samples):
                        for name in ("grasp", "wide", "narrow"):
                            points = np.asarray([item["keypoints_base_mm"][name] for item in samples])
                            keypoint_spread[name] = float(np.max(np.linalg.norm(
                                points - np.median(points, axis=0), axis=1,
                            )))
                        spread = max(spread, *keypoint_spread.values())
                    if spread > 2 or angular > 2:
                        last_error = f"unstable {fields[1]}: {spread:.2f}mm, {angular:.2f}deg"
                        continue
                    result.update(
                        profile_sha256=digest(profile),
                        calibration_id=self.calibration_id,
                        frame_id=self.station["base_frame"],
                        target=request.target,
                        stability=dict(frames=frames, spread_mm=spread, spread_deg=angular,
                                       keypoint_spread_mm=keypoint_spread),
                    )
                    atomic_json(folder / "observation.json", result)
                    atomic_json(folder / "frame_estimates.json", samples)
                    cv2.imwrite(str(folder / "color.png"), image)
                    observation = Observation()
                    observation.header = msg.header
                    observation.header.frame_id = self.station["base_frame"]
                    observation.target = request.target
                    observation.position_mm = list(map(float, result["position_base_mm"]))
                    observation.confidence = float(result.get("confidence", 1.0))
                    observation.confidence_kind = result.get("confidence_kind", "geometry_checks")
                    observation.calibration_id = self.calibration_id
                    observation.quality_json = json.dumps(result)
                    if fields[1] == "fixture":
                        R = np.array(result["T_base_fixture"])[:3, :3]
                    else:
                        R = Rotation.from_euler(
                            "z", result["yaw_base_deg"], degrees=True
                        ).as_matrix()
                    observation.orientation_xyzw = Rotation.from_matrix(R).as_quat().tolist()
                    response.success = True
                    response.observation = observation
                    summary = dict(
                        storage.metadata(), workpiece=profile["id"], command="observe_" + fields[1],
                        status="success", target=request.target, frames=frames,
                    )
                    storage.finish(summary, atomic_json)
                    response.artifact_dir = str(storage.path)
                    response.snapshot_json = json.dumps(result)
                    self.publisher.publish(observation)
                    return response
                except (ValueError, cv2.error) as error:
                    last_error = str(error)
                    samples.clear()
            raise ConfigurationError("LOCALIZATION_FAILED", last_error)
        except Exception as error:
            response.success = False
            response.error_code = getattr(error, "code", "LOCALIZATION_FAILED")
            response.message = str(error)
            if storage is not None:
                atomic_json(
                    storage.path / "failure.json",
                    dict(error_code=response.error_code, reason=str(error)),
                )
                summary = dict(
                    storage.metadata(), workpiece=request.target.split("/")[0],
                    command="observe_" + kind, status="failed", target=request.target,
                    error_code=response.error_code, reason=str(error),
                )
                storage.finish(summary, atomic_json)
                response.artifact_dir = str(storage.path)
            return response
        finally:
            self.busy.release()


def main():
    rclpy.init()
    node = MainCameraNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    finally:
        node.worker.close()
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
