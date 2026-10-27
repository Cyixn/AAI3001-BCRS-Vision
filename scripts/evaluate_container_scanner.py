"""Evaluate scanner-visible bottle/can boxes on a reserved YOLO split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from bcrs_vision.detector_app import UltralyticsDetector


def iou(left: list[float], right: list[float]) -> float:
    x1, y1 = max(left[0], right[0]), max(left[1], right[1])
    x2, y2 = min(left[2], right[2]), min(left[3], right[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    left_area = (left[2] - left[0]) * (left[3] - left[1])
    right_area = (right[2] - right[0]) * (right[3] - right[1])
    return intersection / max(1, left_area + right_area - intersection)


def evaluate(weights: Path, dataset: Path, split: str = "test") -> dict:
    detector = UltralyticsDetector(weights, device="cpu")
    class_names = {0: "plastic_bottle", 1: "metal_can"}
    rows = []
    for image_path in sorted((dataset / "images" / split).glob("*.jpg")):
        with Image.open(image_path) as image:
            width, height = image.size
        truths = []
        for line in (dataset / "labels" / split / f"{image_path.stem}.txt").read_text().splitlines():
            category, cx, cy, bw, bh = line.split()
            cx, cy, bw, bh = map(float, (cx, cy, bw, bh))
            truths.append((class_names[int(category)],
                           [(cx - bw / 2) * width, (cy - bh / 2) * height,
                            (cx + bw / 2) * width, (cy + bh / 2) * height]))
        result = detector.predict(image_path.read_bytes(), fast=True)
        rows.append({"image": image_path.name, "truth": len(truths),
                     **match_image(truths, result["detections"]),
                     "inference_ms": result["inference_ms"]})
    return {"weights": str(weights), "split": split,
            "images": len(rows), "correct": sum(row["correct"] for row in rows),
            "truth": sum(row["truth"] for row in rows),
            "extra": sum(row["extra"] for row in rows),
            "correct_by_class": {c: sum(row["correct_by_class"][c] for row in rows) for c in CLASSES},
            "truth_by_class": {c: sum(row["truth_by_class"][c] for row in rows) for c in CLASSES},
            "rows": rows}


CLASSES = ("plastic_bottle", "metal_can")


def match_image(truths: list[tuple[str, list[float]]], detections: list[dict]) -> dict:
    """Greedy same-class matching at IoU >= 0.5, counted per class."""
    matched = set()
    correct = {c: 0 for c in CLASSES}
    for truth_class, truth_box in truths:
        choices = [(index, iou(truth_box, detection["bbox_xyxy"]))
                   for index, detection in enumerate(detections)
                   if index not in matched and detection["class_name"] == truth_class]
        if choices:
            index, overlap = max(choices, key=lambda item: item[1])
            if overlap >= 0.5:
                matched.add(index)
                correct[truth_class] += 1
    return {"correct": len(matched), "extra": len(detections) - len(matched), "correct_by_class": correct,
            "truth_by_class": {c: sum(1 for t, _ in truths if t == c) for c in CLASSES}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.weights, args.dataset, args.split), indent=2))


if __name__ == "__main__":
    main()
