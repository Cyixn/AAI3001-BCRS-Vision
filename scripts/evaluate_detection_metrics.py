"""Model-level detection metrics for container detectors: one plain predict call per image.

Reports Ultralytics val (P, R, F1, mAP50, mAP50-95 per class, with and without NMS) and our
own counts at chosen confidences: TP, FP, FN, precision, recall, F1, mean IoU and box Dice of
matched boxes, Dice loss and Tversky loss over the counts. This is not the full scanner
(no extra views, merging or face filter); see compare_detection_resolution.py for that.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

CLASSES = ("plastic_bottle", "metal_can")
# Tversky weights: alpha on FP, beta on FN (Salehi et al. 2017). beta > alpha punishes misses.
ALPHA, BETA = 0.3, 0.7
CONF_GRID = [round(0.05 * step, 2) for step in range(1, 20)]


def iou(a: list[float], b: list[float]) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_boxes(truths: list, preds: list, conf: float, iou_thr: float = 0.5) -> dict:
    """Greedy match, most confident box first, to the best unmatched same-class truth.

    truths: [(class_id, xyxy)]; preds: [(class_id, confidence, xyxy)].
    Returns per-class TP/FP/FN lists, IoUs of the matched pairs and how many missed
    truths were boxed at IoU >= iou_thr with the other class.
    """
    kept = sorted((p for p in preds if p[1] >= conf), key=lambda p: -p[1])
    tp, fp = [0] * len(CLASSES), [0] * len(CLASSES)
    matched, ious = set(), []
    for cls, _, box in kept:
        best, best_iou = None, iou_thr
        for index, (truth_cls, truth_box) in enumerate(truths):
            if index in matched or truth_cls != cls:
                continue
            overlap = iou(box, truth_box)
            if overlap >= best_iou:
                best, best_iou = index, overlap
        if best is None:
            fp[cls] += 1
        else:
            matched.add(best)
            tp[cls] += 1
            ious.append(best_iou)
    fn = [0] * len(CLASSES)
    wrong_class = 0
    for index, (truth_cls, truth_box) in enumerate(truths):
        if index in matched:
            continue
        fn[truth_cls] += 1
        wrong_class += any(cls != truth_cls and iou(box, truth_box) >= iou_thr for cls, _, box in kept)
    return {"tp": tp, "fp": fp, "fn": fn, "ious": ious, "wrong_class": wrong_class}


def summarise(tp: int, fp: int, fn: int, ious: list[float]) -> dict:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    dice = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0   # equals F1 over counts
    tversky = tp / (tp + ALPHA * fp + BETA * fn) if tp + fp + fn else 1.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": dice,
            "dice_loss": 1 - dice, "tversky_index": tversky, "tversky_loss": 1 - tversky,
            "mean_iou": sum(ious) / len(ious) if ious else None,
            "mean_box_dice": sum(2 * v / (1 + v) for v in ious) / len(ious) if ious else None}


def score_split(images: list[dict], conf: float) -> dict:
    """Sum matches over images, overall and per class."""
    totals = {"tp": [0, 0], "fp": [0, 0], "fn": [0, 0]}
    ious, wrong, images_with_fp, exact = [], 0, 0, 0
    for image in images:
        result = match_boxes(image["truths"], image["preds"], conf)
        for key in totals:
            totals[key] = [a + b for a, b in zip(totals[key], result[key])]
        ious += result["ious"]
        wrong += result["wrong_class"]
        images_with_fp += sum(result["fp"]) > 0
        exact += sum(result["fp"]) == 0 and sum(result["fn"]) == 0
    overall = summarise(sum(totals["tp"]), sum(totals["fp"]), sum(totals["fn"]), ious)
    overall.update(wrong_class=wrong, images_with_fp=images_with_fp, exact_images=exact)
    per_class = {name: summarise(totals["tp"][i], totals["fp"][i], totals["fn"][i], [])
                 for i, name in enumerate(CLASSES)}
    for stats in per_class.values():
        stats.pop("mean_iou"), stats.pop("mean_box_dice")
    return {"conf": conf, "overall": overall, "per_class": per_class}


def read_split(images_dir: Path, labels_dir: Path | None) -> list[tuple[Path, list]]:
    from PIL import Image

    rows = []
    for path in sorted(p for p in images_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}):
        truths = []
        if labels_dir is not None:
            with Image.open(path) as image:
                width, height = image.size
            for line in (labels_dir / f"{path.stem}.txt").read_text(encoding="utf-8-sig").splitlines():
                if line.strip():
                    cls, cx, cy, bw, bh = line.split()
                    cx, cy, bw, bh = map(float, (cx, cy, bw, bh))
                    truths.append((int(cls), [(cx - bw / 2) * width, (cy - bh / 2) * height,
                                              (cx + bw / 2) * width, (cy + bh / 2) * height]))
        rows.append((path, truths))
    return rows


# Post-processing modes. Ultralytics 8.4: nms=False selects YOLO26's NMS-free one-to-one
# head; leaving nms unset (what the app does) runs NMS at `iou` on the one-to-many head.
POSTPROCESS = {"nms_iou0.7 (app default)": {"iou": 0.7}, "nms_iou0.5": {"iou": 0.5},
               "nms_free": {"nms": False}}


def predict(model, rows: list, imgsz: int, device: str, **mode) -> list[dict]:
    images = []
    for path, truths in rows:
        result = model.predict(str(path), imgsz=imgsz, conf=0.01, device=device, verbose=False,
                               **mode)[0]
        boxes = result.boxes
        preds = [(int(c), float(s), b) for c, s, b in
                 zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist())]
        images.append({"image": path.name, "truths": truths, "preds": preds})
    return images


def ultralytics_val(weights: Path, data: Path, imgsz: int, device: str, **mode) -> dict:
    from ultralytics import YOLO

    metrics = YOLO(str(weights)).val(data=str(data), split="test", imgsz=imgsz, batch=8,
                                     device=device, plots=False, verbose=False, **mode)
    box = metrics.box
    per_class = {CLASSES[int(c)]: {"precision": float(box.p[i]), "recall": float(box.r[i]),
                                   "f1": float(box.f1[i]), "map50": float(box.ap50[i]),
                                   "map50_95": float(box.ap[i])}
                 for i, c in enumerate(box.ap_class_index)}
    return {"precision": float(box.mp), "recall": float(box.mr),
            "f1": float(sum(box.f1) / len(box.f1)), "map50": float(box.map50),
            "map50_95": float(box.map), "per_class": per_class}


def evaluate(models: dict[str, Path], splits: dict, empty_dirs: list[Path], *, imgsz: int,
             device: str, operating_conf: float) -> dict:
    from ultralytics import YOLO

    empty_rows = [row for folder in empty_dirs for row in read_split(folder, None)]
    report = {"imgsz": imgsz, "operating_conf": operating_conf, "alpha_fp": ALPHA, "beta_fn": BETA,
              "iou_match": 0.5, "models": {}}
    for label, weights in models.items():
        # One model object per mode: after a call with nms=False, Ultralytics 8.4 keeps the
        # NMS-free head for later calls that leave nms unset.
        model = YOLO(str(weights))
        mode_models = {name: YOLO(str(weights)) for name in POSTPROCESS}
        entry = {"weights": str(weights), "splits": {}}
        for split, spec in splits.items():
            rows = read_split(spec["images"], spec["labels"])
            images = predict(model, rows, imgsz, device)
            entry["splits"][split] = {
                "images": len(images),
                "truth": sum(len(image["truths"]) for image in images),
                "ultralytics": {name: ultralytics_val(weights, spec["yaml"], imgsz, device, **mode)
                                for name, mode in POSTPROCESS.items()},
                "operating_by_postprocess": {
                    name: score_split(predict(mode_models[name], rows, imgsz, device, **mode),
                                      operating_conf)
                    for name, mode in POSTPROCESS.items()},
                "operating": score_split(images, operating_conf),
                "curve": [score_split(images, conf) for conf in CONF_GRID]}
        empty = predict(model, empty_rows, imgsz, device)
        entry["empty"] = {"frames": len(empty), "curve": [
            {"conf": conf, "boxes": sum(sum(p[1] >= conf for p in e["preds"]) for e in empty),
             "frames_with_box": sum(any(p[1] >= conf for p in e["preds"]) for e in empty)}
            for conf in [operating_conf] + CONF_GRID]}
        report["models"][label] = entry
        print(label, {s: round(v["operating"]["overall"]["f1"], 3) for s, v in entry["splits"].items()},
              "empty frames boxed:", entry["empty"]["curve"][0]["frames_with_box"], flush=True)
    return report


DEFAULT_MODELS = {
    "deployed (negatives s3002)": "drive-v2-negatives-seed3002",
    "negatives s3001": "drive-v2-negatives-seed3001",
    "negatives s3003": "drive-v2-negatives-seed3003",
    "mix25-neg s3001": "mix25neg-seed3001",
    "mix25-neg s3002": "mix25neg-seed3002",
    "mix25-neg s3003": "mix25neg-seed3003",
    "mix25 s3001": "mix25-seed3001",
    "multi s3003": "multi-v1-seed3003",
    "pilot50 (start)": "pilot50-yolo26n-seed3001",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs/detect"))
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--empty", type=Path, default=Path("data/interim/no-container-frames/holdout"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.30, help="operating confidence (hosted display)")
    parser.add_argument("--device", default="0")
    parser.add_argument("--output", type=Path, default=Path("runs/detect/detection-metrics.json"))
    args = parser.parse_args()
    splits = {}
    for split, folder in {"real35": "container-drive-v2-negatives", "multi150": "container-multi-v1"}.items():
        root = args.data / folder
        splits[split] = {"images": root / "images/test", "labels": root / "labels/test",
                         "yaml": root / "dataset.yaml"}
    models = {label: args.runs / run / "weights/best.pt" for label, run in DEFAULT_MODELS.items()}
    report = evaluate(models, splits, sorted(p for p in args.empty.iterdir() if p.is_dir()),
                      imgsz=args.imgsz, device=args.device, operating_conf=args.conf)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
