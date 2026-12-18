"""Offline-only fine-tune of the original two-class pose weights on approved B labels."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("expected_sha256")
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=60)
    args = parser.parse_args()

    import cv2
    import yaml
    from ultralytics import YOLO
    from ultralytics.data import utils as data_utils
    from ultralytics.models.yolo.pose import PoseTrainer

    class LocalPoseTrainer(PoseTrainer):
        def read_results_csv(self):
            # Checkpoint metadata only; this does not affect optimization.
            with self.csv.open(newline="") as stream:
                reader = csv.DictReader(stream)
                columns = {name: [] for name in reader.fieldnames or ()}
                for row in reader:
                    for name, values in columns.items():
                        values.append(float(row[name]))
            return columns

    source = json.loads(args.annotations.read_text())
    if source["keypoint_order"] != ["grasp", "wide", "narrow"] or source["class_id"] != 1:
        raise ValueError("Unexpected label contract")
    if hashlib.sha256(args.weights.read_bytes()).hexdigest() != args.expected_sha256:
        raise ValueError("Original model hash mismatch")

    jobs = []
    for frame in source["frames"]:
        if frame["keypoint_status"] != "approved_by_user":
            continue
        image = args.annotations.parent / frame["image"]
        height, width = cv2.imread(str(image)).shape[:2]
        x1, y1, x2, y2 = frame["box"]
        points = frame["keypoints"]
        if not (
            0 <= x1 < x2 < width and 0 <= y1 < y2 < height
            and len(points) == 3
            and all(x1 <= x <= x2 and y1 <= y <= y2 for x, y in points)
        ):
            raise ValueError(f"Invalid label in {image}")
        values = [(x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
                  (x2 - x1) / width, (y2 - y1) / height]
        for x, y in points:
            values.extend((x / width, y / height, 2))
        split = "val" if image.name in {"candidate_34.png", "candidate_37.png"} else "train"
        jobs.append((image, split, "1 " + " ".join(f"{v:.8g}" for v in values)))
    if len(jobs) != 10 or sum(split == "val" for _, split, _ in jobs) != 2:
        raise ValueError("Pilot requires ten approved annotations and its fixed 8/2 split")

    root = args.output.resolve()
    root.mkdir(exist_ok=False)
    dataset = root / "dataset"
    for image, split, values in jobs:
        image_dir, label_dir = dataset / "images" / split, dataset / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(image, image_dir / image.name)
        (label_dir / f"{image.stem}.txt").write_text(values + "\n")
    data = {
        "path": str(dataset), "train": "images/train", "val": "images/val",
        "names": {0: "workpiece_a", 1: "workpiece_b"}, "kpt_shape": [3, 3],
    }
    spec = dataset / "data.yaml"
    spec.write_text(yaml.safe_dump(data, sort_keys=False))
    shutil.copyfile(args.annotations, root / "approved_annotations.json")

    model = YOLO(str(args.weights))
    if model.names != data["names"] or list(model.model.yaml["kpt_shape"]) != [3, 3]:
        raise ValueError("Original checkpoint is incompatible with the dataset")
    # No plotting fonts needed for this local run.
    data_utils.check_font = lambda *_: None
    model.train(
        trainer=LocalPoseTrainer, data=str(spec), device=0, imgsz=640,
        epochs=args.epochs, batch=4, nbs=4, workers=0,
        project=str(root), name="train", seed=42, amp=False, plots=False,
        optimizer="AdamW", lr0=0.001, patience=0, warmup_epochs=2,
        mosaic=0, mixup=0, fliplr=0, flipud=0, degrees=0,
        translate=0.03, scale=0.12, hsv_h=0, hsv_s=0.15, hsv_v=0.20,
    )


if __name__ == "__main__":
    main()
