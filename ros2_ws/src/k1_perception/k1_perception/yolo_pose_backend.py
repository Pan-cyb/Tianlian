"""YOLO-only calibrated planar workpiece localization (no contour gate)."""

import json
from pathlib import Path
import select
import subprocess
import tempfile
import os
import cv2
import numpy as np
from k1_assembly.configuration import ConfigurationError as Rejected


class PoseWorker:
    """Persistent CUDA subprocess, isolating torch/numpy from ROS cv_bridge."""

    def __init__(self, settings):
        self.request_id = 0
        self.directory = tempfile.TemporaryDirectory(prefix="assembly_yolo_")
        Path(settings["artifact_root"]).mkdir(parents=True, exist_ok=True)
        self.log = open(Path(settings["artifact_root"]) / "yolo_worker.log", "a", buffering=1)
        self.process = subprocess.Popen(
            [
                settings["yolo_python"],
                str(Path(__file__).with_name("yolo_worker.py")),
                "--weights",
                settings["yolo_weights"],
                "--sha256",
                settings["yolo_weights_sha256"],
                "--device",
                str(settings.get("yolo_device", 0)),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            text=True,
            bufsize=1,
            env=dict(
                os.environ,
                YOLO_CONFIG_DIR=str(
                    settings.get(
                        "yolo_config_dir",
                        Path(settings["yolo_python"]).parents[2] / "ultralytics_config",
                    )
                ),
            ),
        )
        try:
            ready = self.read(40)
            if not ready.get("ready"):
                raise ValueError("worker not ready")
            classes = ready.get("classes", {})
            if any(classes.get(key) != name for key, name in settings["yolo_classes"].items()):
                raise ValueError("configured workpiece class IDs/names do not match YOLO weights")
        except Exception:
            self.close()
            raise

    def read(self, timeout):
        if not select.select([self.process.stdout], [], [], timeout)[0]:
            self.close()  # Never reuse a late response as the next fresh frame.
            raise Rejected("YOLO_TIMEOUT", "YOLO worker response timeout")
        line = self.process.stdout.readline()
        if not line:
            raise Rejected("YOLO_FAILED", "YOLO worker exited; inspect yolo_worker.log")
        result = json.loads(line)
        if "error" in result:
            raise Rejected("YOLO_FAILED", result["error"])
        return result

    def predict(self, image, confidence):
        if self.process.poll() is not None:
            raise Rejected("YOLO_FAILED", "YOLO worker unavailable; restart camera node")
        path = Path(self.directory.name) / "frame.png"
        if not cv2.imwrite(str(path), image):
            raise ValueError("failed to pass image to YOLO")
        self.request_id += 1
        self.process.stdin.write(
            json.dumps(dict(image=str(path), confidence=confidence, request_id=self.request_id))
            + "\n"
        )
        self.process.stdin.flush()
        response = self.read(5)
        if response.get("request_id") != self.request_id:
            self.close()
            raise Rejected("YOLO_FAILED", "worker frame correlation mismatch")
        self.last_detections = response["detections"]
        return self.last_detections

    def close(self):
        if hasattr(self, "process"):
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            for stream in [self.process.stdin, self.process.stdout]:
                if stream:
                    stream.close()
        if hasattr(self, "log"):
            self.log.close()
        self.directory.cleanup()


def project_detections(detections, image_shape, settings, cfg, K, D, C, roi=None):
    from .projection_geometry import rays, rigid

    if not rigid(C):
        raise ValueError("invalid camera-to-base transform")
    if cfg["localization"]["mode"] != "known_plane":
        raise ValueError("YOLO requires known plane")
    if tuple(image_shape[1::-1]) != tuple(settings["yolo_image_size"]):
        raise ValueError("unexpected image resolution")
    x, y, w, h = cfg["roi_xywh"]
    lo = np.array([x, y], float)
    hi = lo + [w, h]
    if roi is not None:
        rx, ry, rw, rh = roi
        lo = np.maximum(lo, [rx, ry])
        hi = np.minimum(hi, [rx + rw, ry + rh])
    if np.any(hi <= lo):
        raise Rejected("BAD_REQUEST", "ROI outside approved pickup region")

    def plane(pixel):
        ray = C[:3, :3] @ rays([pixel], K, D)[0]
        if abs(ray[2]) < 0.2:
            raise ValueError("ray parallel to plane")
        distance = (cfg["localization"]["world_surface_z_mm"] - C[2, 3]) / ray[2]
        if distance <= 0:
            raise ValueError("projection behind camera")
        return C[:3, 3] + distance * ray

    results = []
    for d in detections:
        cls = int(d["class_id"])
        points = np.asarray(d["keypoints"], float)
        scores = np.asarray(d["keypoint_confidence"], float)
        box = np.asarray(d["box"], float)
        if str(cls) not in settings["yolo_classes"]:
            continue
        if points.shape != (3, 2) or scores.shape != (3,) or box.shape != (4,):
            raise ValueError("YOLO output mismatch")
        if not np.isfinite(np.r_[points.ravel(), scores, box, d["confidence"]]).all():
            raise ValueError("non-finite YOLO output")
        if (
            d["confidence"] < settings["yolo_confidence"]
            or min(scores) < settings["yolo_keypoint_confidence"]
        ):
            continue
        if np.any(points <= lo) or np.any(points >= hi):
            continue
        if np.any(box[:2] < lo) or np.any(box[2:] > hi) or np.any(box[2:] <= box[:2]):
            continue
        grasp, wide, narrow = points
        if np.linalg.norm(wide - narrow) < settings["yolo_min_axis_px"]:
            continue
        margin = settings["yolo_box_margin_px"]
        if np.any(points < box[:2] - margin) or np.any(points > box[2:] + margin):
            continue
        p = plane(grasp)
        axis = plane(wide) - plane(narrow)
        axis[2] = 0
        if np.linalg.norm(axis) < 1e-6:
            continue
        axis /= np.linalg.norm(axis)
        # Slight box error must not clip the material used by collision sizing.
        x1, y1 = np.floor(np.maximum(box[:2] - margin, lo)).astype(int)
        x2, y2 = np.ceil(np.minimum(box[2:] + margin, hi)).astype(int)
        direction = wide - narrow
        angle = float(np.degrees(np.arctan2(direction[1], direction[0])) % 360)
        results.append(
            dict(
                backend="yolo_pose",
                class_id=cls,
                class_name=settings["yolo_classes"][str(cls)],
                confidence=float(d["confidence"]),
                confidence_kind="YOLO_score",
                reference_pixel=grasp.tolist(),
                position_base_mm=p.tolist(),
                position_camera_mm=(C[:3, :3].T @ (p - C[:3, 3])).tolist(),
                wide_end_axis_base=axis.tolist(),
                yaw_base_deg=float(np.degrees(np.arctan2(axis[1], axis[0]))),
                detection=dict(
                    bbox_xywh=list(map(int, [x1, y1, x2 - x1, y2 - y1])),
                    raw_yolo_bbox_xyxy=box.tolist(),
                    wide_end_angle_deg=angle,
                    direction_valid=True,
                ),
                yolo_keypoints_px=points.tolist(),
                keypoints_base_mm={
                    name: plane(pixel).tolist()
                    for name, pixel in zip(("grasp", "wide", "narrow"), points)
                },
                yolo_keypoint_confidence=scores.tolist(),
                keypoint_order=["grasp", "wide", "narrow"],
                weights_sha256=settings["yolo_weights_sha256"],
                localization_method="yolo_pose_known_world_plane",
                plane_z_mm=cfg["localization"]["world_surface_z_mm"],
                surface_normal_base=[0.0, 0.0, 1.0],
                surface_tilt_deg=0.0,
                reference_definition="labeled grasp point; legacy midpoint offset NOT applied",
                depth_used_for_position=False,
                grasp_verified=False,
            )
        )
    return results


def estimate_with_yolo(image, model, settings, cfg, K, D, C, roi=None, target_class=None):
    if model is None:
        model = PoseWorker(settings)
    instances = project_detections(
        model.predict(image, settings["yolo_confidence"]), image.shape, settings, cfg, K, D, C, roi
    )
    name = target_class or settings["workpiece_target_class"]
    selected = [x for x in instances if x["class_name"] == name]
    if len(selected) != 1:
        raise Rejected("YOLO_REJECTED", f"need exactly one approved {name}; found {len(selected)}")
    result = dict(selected[0])
    result.update(instances=instances, selected_class=name)
    return result, model
