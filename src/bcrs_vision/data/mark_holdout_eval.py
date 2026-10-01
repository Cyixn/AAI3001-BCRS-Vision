"""Compare mark checkpoints on the same reserved photos at a fixed threshold."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _iou(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (area_a + area_b - intersection) if area_a + area_b > intersection else 0.0


def _ground_truth(label: Path, width: int, height: int) -> list[list[float]]:
    boxes = []
    for line in label.read_text(encoding="utf-8").splitlines():
        class_id, cx, cy, bw, bh = (float(x) for x in line.split())
        if class_id != 0:
            raise ValueError(f"unexpected class in {label}")
        boxes.append([(cx-bw/2)*width, (cy-bh/2)*height,
                      (cx+bw/2)*width, (cy+bh/2)*height])
    return boxes


def evaluate(weights: Path, dataset: Path, confidence: float = 0.25,
             image_size: int = 960) -> dict:
    from ultralytics import YOLO

    images = sorted((dataset / "images/test").glob("*.jpg"))
    if not images:
        raise ValueError(f"no test images in {dataset}")
    model = YOLO(str(weights))
    per_image = []
    for image in images:
        result = model.predict(str(image), imgsz=image_size, conf=confidence,
                               device="cpu", verbose=False)[0]
        height, width = result.orig_shape
        truth = _ground_truth(dataset / "labels/test" / f"{image.stem}.txt", width, height)
        predictions = result.boxes.xyxy.cpu().tolist()
        scores = result.boxes.conf.cpu().tolist()
        matched = set()
        tp = 0
        for prediction, _score in sorted(zip(predictions, scores), key=lambda item: -item[1]):
            candidates = [(index, _iou(prediction, box)) for index, box in enumerate(truth)
                          if index not in matched]
            if candidates:
                index, overlap = max(candidates, key=lambda item: item[1])
                if overlap >= 0.5:
                    matched.add(index)
                    tp += 1
        per_image.append({"image": image.name, "truth": len(truth),
                          "predictions": len(predictions), "tp": tp,
                          "fp": len(predictions)-tp, "fn": len(truth)-tp})
    totals = {key: sum(row[key] for row in per_image) for key in ("truth", "predictions", "tp", "fp", "fn")}
    totals["positive_images_detected"] = sum(row["truth"] > 0 and row["tp"] > 0 for row in per_image)
    totals["positive_images"] = sum(row["truth"] > 0 for row in per_image)
    totals["negative_images_with_false_box"] = sum(row["truth"] == 0 and row["fp"] > 0 for row in per_image)
    totals["negative_images"] = sum(row["truth"] == 0 for row in per_image)
    return {"weights": str(weights), "dataset": str(dataset),
            "confidence": confidence, "iou_match": 0.5,
            "totals": totals, "per_image": per_image}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("weights", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    results = [evaluate(weights, args.dataset) for weights in args.weights]
    report = json.dumps(results, indent=2) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
