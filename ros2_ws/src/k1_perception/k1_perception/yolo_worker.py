"""JSON-lines CUDA inference worker. Does not import ROS."""

import argparse
import contextlib
import hashlib
import json
from pathlib import Path
import sys


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--device", default="0")
    args = p.parse_args()
    # First-run Ultralytics settings messages must not corrupt the JSON protocol.
    with contextlib.redirect_stdout(sys.stderr):
        import cv2
        import torch
        from ultralytics import YOLO

    assert torch.cuda.is_available(), "CUDA unavailable"
    assert hashlib.sha256(Path(args.weights).read_bytes()).hexdigest() == args.sha256, (
        "model SHA256 mismatch"
    )
    with contextlib.redirect_stdout(sys.stderr):
        model = YOLO(args.weights)
        assert len(set(model.names.values())) == len(model.names), "duplicate model classes"
        assert list(model.model.yaml["kpt_shape"]) == [3, 3], "model keypoint shape mismatch"
        import numpy as np

        model.predict(
            np.zeros((480, 640, 3), np.uint8), device=args.device, imgsz=640, verbose=False
        )
    print(
        json.dumps(dict(ready=True, classes={str(k): v for k, v in model.names.items()})),
        flush=True,
    )
    for line in sys.stdin:
        try:
            request = json.loads(line)
            image = cv2.imread(request["image"])
            if image is None:
                raise ValueError("image unavailable")
            with contextlib.redirect_stdout(sys.stderr):
                prediction = model.predict(
                    image, imgsz=640, conf=request["confidence"], device=args.device, verbose=False
                )[0]
            detections = []
            for i, box in enumerate(prediction.boxes):
                detections.append(
                    dict(
                        class_id=int(box.cls.item()),
                        confidence=float(box.conf.item()),
                        box=box.xyxy[0].cpu().tolist(),
                        keypoints=prediction.keypoints.xy[i].cpu().tolist(),
                        keypoint_confidence=prediction.keypoints.conf[i].cpu().tolist(),
                    )
                )
            print(
                json.dumps(dict(detections=detections, request_id=request["request_id"])),
                flush=True,
            )
        except Exception as exc:
            print(json.dumps(dict(error=str(exc))), flush=True)


if __name__ == "__main__":
    main()
