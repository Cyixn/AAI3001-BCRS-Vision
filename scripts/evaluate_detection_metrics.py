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
    return {"tp": tp, "fp": fp, "fn": fn, "ious": ious, "wrong_class": wrong_class,
            "either_class_tp": either_class_tp(truths, kept, iou_thr)}


def either_class_tp(truths: list, kept: list, iou_thr: float = 0.5) -> int:
    """Items boxed at IoU >= iou_thr by a box of any class; each box finds one item at most."""
    found, used = 0, set()
    for _, truth_box in truths:
        choices = [(iou(box, truth_box), index) for index, (_, _, box) in enumerate(kept) if index not in used]
        best = max(choices, default=(0.0, None))
        if best[0] >= iou_thr:
            used.add(best[1])
            found += 1
    return found


def wilson(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion."""
    if trials == 0:
        return 0.0, 1.0
    p = successes / trials
    centre = (p + z * z / (2 * trials)) / (1 + z * z / trials)
    half = z * (p * (1 - p) / trials + z * z / (4 * trials * trials)) ** 0.5 / (1 + z * z / trials)
    return max(0.0, centre - half), min(1.0, centre + half)


def bootstrap_f1(images: list[dict], conf: float, resamples: int = 1000, seed: int = 3001) -> tuple[float, float]:
    """95% percentile interval for F1, resampling whole images (items in one photo are not independent)."""
    import random

    counts = [match_boxes(image["truths"], image["preds"], conf) for image in images]
    counts = [(sum(c["tp"]), sum(c["fp"]), sum(c["fn"])) for c in counts]
    rng = random.Random(seed)
    scores = []
    for _ in range(resamples):
        tp = fp = fn = 0
        for _ in counts:
            a, b, c = counts[rng.randrange(len(counts))]
            tp, fp, fn = tp + a, fp + b, fn + c
        scores.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0)
    scores.sort()
    return scores[int(0.025 * (resamples - 1))], scores[int(0.975 * (resamples - 1))]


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
    ious, wrong, either, images_with_fp, exact = [], 0, 0, 0, 0
    for image in images:
        result = match_boxes(image["truths"], image["preds"], conf)
        for key in totals:
            totals[key] = [a + b for a, b in zip(totals[key], result[key])]
        ious += result["ious"]
        wrong += result["wrong_class"]
        either += result["either_class_tp"]
        images_with_fp += sum(result["fp"]) > 0
        exact += sum(result["fp"]) == 0 and sum(result["fn"]) == 0
    tp, fn = sum(totals["tp"]), sum(totals["fn"])
    overall = summarise(tp, sum(totals["fp"]), fn, ious)
    overall.update(wrong_class=wrong, images_with_fp=images_with_fp, exact_images=exact,
                   recall_ci95=list(wilson(tp, tp + fn)),
                   either_class_recall=either / (tp + fn) if tp + fn else 0.0,
                   either_class_recall_ci95=list(wilson(either, tp + fn)))
    per_class = {name: summarise(totals["tp"][i], totals["fp"][i], totals["fn"][i], [])
                 for i, name in enumerate(CLASSES)}
    for stats in per_class.values():
        stats.pop("mean_iou"), stats.pop("mean_box_dice")
    return {"conf": conf, "overall": overall, "per_class": per_class}


def recheck_preds(preds: list, probabilities: list[dict], threshold: float) -> list:
    """Apply the per-box can/bottle check (box_type.recheck_classes) to (class, conf, xyxy) tuples."""
    from bcrs_vision.box_type import recheck_classes

    detections = [{"class_id": c, "class_name": CLASSES[c], "confidence": s, "bbox_xyxy": b} for c, s, b in preds]
    return [(d["class_id"], d["confidence"], d["bbox_xyxy"])
            for d in recheck_classes(detections, probabilities, threshold)]


def average_precision(images: list[dict], cls: int, iou_thr: float = 0.5) -> float:
    """AP at IoU iou_thr for one class, all-point interpolation (VOC 2010+), greedy per image."""
    ranked = []
    total = 0
    for image_index, image in enumerate(images):
        total += sum(t[0] == cls for t in image["truths"])
        ranked += [(s, image_index, b) for c, s, b in image["preds"] if c == cls]
    if total == 0:
        return 0.0
    ranked.sort(key=lambda r: -r[0])
    matched: set = set()
    hits = []
    for _, image_index, box in ranked:
        best, best_iou = None, iou_thr
        for truth_index, (truth_cls, truth_box) in enumerate(images[image_index]["truths"]):
            key = (image_index, truth_index)
            if truth_cls == cls and key not in matched and iou(box, truth_box) >= best_iou:
                best, best_iou = key, iou(box, truth_box)
        if best is not None:
            matched.add(best)
        hits.append(best is not None)
    precisions, recalls, tp = [], [], 0
    for rank, hit in enumerate(hits, 1):
        tp += hit
        precisions.append(tp / rank)
        recalls.append(tp / total)
    ap, previous_recall = 0.0, 0.0
    for i, recall in enumerate(recalls):
        if recall > previous_recall:
            ap += (recall - previous_recall) * max(precisions[i:])
            previous_recall = recall
    return ap


def _operating(key: str):
    return lambda split: split["operating"]["overall"].get(key)


DEFAULT_SEED_METRICS = {
    "f1": _operating("f1"), "recall": _operating("recall"), "either_class_recall": _operating("either_class_recall"),
    "map50_95": lambda split: split["ultralytics"]["nms_iou0.7 (app default)"]["map50_95"]}


def seed_table(report: dict, recipes: dict[str, list[str]], metrics: dict | None = None) -> dict:
    """Median, range and values over the seeds of each recipe, per split and metric.

    metrics maps a name to a reader of one split entry; a metric missing for any seed is left out.
    """
    metrics = metrics or DEFAULT_SEED_METRICS
    table = {}
    for recipe, labels in recipes.items():
        entries = [report["models"][label]["splits"] for label in labels]
        table[recipe] = {}
        for split in entries[0]:
            table[recipe][split] = {}
            for name, read in metrics.items():
                try:
                    values = [read(e[split]) for e in entries]
                except KeyError:
                    continue
                if any(v is None for v in values):
                    continue
                table[recipe][split][name] = {"median": sorted(values)[len(values) // 2], "min": min(values),
                                              "max": max(values), "values": values}
    return table


def pick_recipe(table: dict, split: str = "val", metric: str = "f1") -> str:
    """The recipe with the best median over seeds on the selection split (never test)."""
    return max(table, key=lambda recipe: table[recipe][split][metric]["median"])


def read_split(images_dir: Path, labels_dir: Path | None, keep=lambda stem: True) -> list[tuple[Path, list]]:
    from PIL import Image

    rows = []
    for path in sorted(p for p in images_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
                       and keep(p.stem)):
        truths = []
        if labels_dir is not None:
            with Image.open(path) as image:
                width, height = image.size
            for line in (labels_dir / f"{path.stem}.txt").read_text(encoding="utf-8-sig").splitlines():
                if line.strip() and int(line.split()[0]) < len(CLASSES):  # hand boxes are not truths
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
        # Container classes only, as the app predicts: a hand-class model's hand boxes are dropped.
        result = model.predict(str(path), imgsz=imgsz, conf=0.01, device=device, verbose=False,
                               classes=list(range(len(CLASSES))), **mode)[0]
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


def score_images(images: list[dict], conf: float) -> dict:
    """Operating counts with intervals, own AP50 per class and the F1 curve for one split."""
    ap50 = {name: average_precision(images, index) for index, name in enumerate(CLASSES)}
    return {"operating": score_split(images, conf), "f1_ci95": list(bootstrap_f1(images, conf)),
            "ap50": ap50, "map50": sum(ap50.values()) / len(ap50),
            "curve": [{"conf": c, **{k: score_split(images, c)["overall"][k] for k in ("precision", "recall", "f1")}}
                      for c in CONF_GRID]}


def evaluate_pipeline(detectors: dict[str, Path], checkers: dict[str, Path], splits: dict[str, list],
                      empty_rows: list, *, imgsz: int, device: str, conf: float, threshold: float,
                      tune_on: tuple[str, ...] = ("real_val", "multi_val")) -> dict:
    """One detector call per image, then optionally the per-box can/bottle check.

    Model entries are "<detector> + <checker or none>". The confidence is also tuned on the
    tune_on splits and every split is rescored at it (tuned_conf, tuned).
    """
    from PIL import Image, ImageOps
    from ultralytics import YOLO

    from bcrs_vision.box_type import BoxType

    loaded = {label: BoxType(path) for label, path in checkers.items()}
    for checker in loaded.values():
        checker.model.to("cpu" if device == "cpu" else "cuda")
    report = {"imgsz": imgsz, "operating_conf": conf, "check_threshold": threshold, "iou_match": 0.5,
              "detectors": {k: str(v) for k, v in detectors.items()},
              "checkers": {k: str(v) for k, v in checkers.items()}, "models": {}}
    for detector_label, weights in detectors.items():
        model = YOLO(str(weights))
        variants = {name: {} for name in ["none", *loaded]}
        for split, rows in {**splits, "empty": empty_rows}.items():
            images = predict(model, rows, imgsz, device)
            variants["none"][split] = images
            for name in loaded:
                variants[name][split] = []
            for (path, _), image in zip(rows, images):
                kept = [p for p in image["preds"] if p[1] >= CONF_GRID[0]]
                picture = None
                if loaded and kept:
                    with Image.open(path) as opened:
                        picture = ImageOps.exif_transpose(opened).convert("RGB")
                for name, checker in loaded.items():
                    probs = checker.check(picture, [p[2] for p in kept])
                    variants[name][split].append({**image, "preds": recheck_preds(kept, probs, threshold)})
        for name, by_split in variants.items():
            tune = [image for split in tune_on if split in by_split for image in by_split[split]]
            tuned_conf = max(CONF_GRID, key=lambda c: score_split(tune, c)["overall"]["f1"]) if tune else conf
            entry = {"splits": {}, "tuned_conf": tuned_conf}
            for split, images in by_split.items():
                if split == "empty":
                    entry["empty"] = {"frames": len(images), **{
                        f"conf_{c}": {"boxes": sum(sum(p[1] >= c for p in e["preds"]) for e in images),
                                      "frames_with_box": sum(any(p[1] >= c for p in e["preds"]) for e in images)}
                        for c in (conf, tuned_conf)}}
                    continue
                entry["splits"][split] = {**score_images(images, conf),
                                          "tuned": score_split(images, tuned_conf)["overall"]}
            label = f"{detector_label} + {name}"
            report["models"][label] = entry
            print(label, {s: round(v["operating"]["overall"]["f1"], 3) for s, v in entry["splits"].items()},
                  "empty frames boxed:", entry["empty"][f"conf_{conf}"]["frames_with_box"], flush=True)
    return report


PIPELINE_SEED_METRICS = {
    "f1": _operating("f1"), "recall": _operating("recall"), "either_class_recall": _operating("either_class_recall"),
    "wrong_class": _operating("wrong_class"), "fp": _operating("fp"), "map50": lambda split: split["map50"],
    "tuned_f1": lambda split: split["tuned"]["f1"]}
PIPELINE_DETECTORS = {f"{recipe} s{seed}": f"{run}-seed{seed}" for recipe, run in
                      {"negatives": "drive-v2-negatives", "mix25": "mix25", "mix25-neg": "mix25neg",
                       "mix25-neg-real": "mix25negreal", "mix25-neg-real-26s": "mix25negreal-s",
                       "hand-v1-26s": "hand-v1-s"}.items()
                      for seed in (3001, 3002, 3003)}


def pipeline_recipes(checkers: list[str], seeds=(3001, 3002, 3003)) -> dict[str, list[str]]:
    """Detector seed k is paired with the checker seed<k> of each check version, so each recipe has three seeds.

    Checker labels are "seed<k>" (named "box check") or "<version>/seed<k>" (named by version).
    """
    versions = sorted({c.rsplit("/", 1)[0] if "/" in c else "" for c in checkers})
    recipes = {}
    for recipe in dict.fromkeys(label.rsplit(" s", 1)[0] for label in PIPELINE_DETECTORS):
        recipes[f"{recipe} + none"] = [f"{recipe} s{s} + none" for s in seeds]
        for version in versions:
            names = [f"{version}/seed{s}" if version else f"seed{s}" for s in seeds]
            if all(name in checkers for name in names):
                recipes[f"{recipe} + {version or 'box check'}"] = [f"{recipe} s{s} + {n}" for s, n in zip(seeds, names)]
    return recipes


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
    parser.add_argument("--box-type", type=Path, nargs="+",
                        help="pipeline mode: per-box can/bottle check checkpoints, one per seed, after one detector call")
    parser.add_argument("--check-threshold", type=float, default=0.5)
    parser.add_argument("--balanced", type=Path,
                        help="pipeline mode: also score the balanced test sets (build_balanced_test_sets.py output)")
    parser.add_argument("--real-multi", type=Path,
                        help="pipeline mode: reviewed real multi-item photos; --real-val-layouts of train become a val split")
    parser.add_argument("--real-val-layouts", nargs="*", default=["S5"])
    args = parser.parse_args()
    if args.box_type:
        splits = {}
        for split, (folder, part) in {"real_val": ("container-drive-v2-negatives", "val"),
                                      "real35": ("container-drive-v2-negatives", "test"),
                                      "multi_val": ("container-multi-v1", "val"),
                                      "multi150": ("container-multi-v1", "test")}.items():
            splits[split] = read_split(args.data / folder / "images" / part, args.data / folder / "labels" / part)
        tune_on = ("real_val", "multi_val")
        if args.real_multi:
            held_out = set(args.real_val_layouts)
            splits["real_multi_val"] = read_split(args.real_multi / "images/train", args.real_multi / "labels/train",
                                                  keep=lambda stem: stem.split("-")[0] in held_out)
            tune_on += ("real_multi_val",)
        if args.balanced:
            for name in ("real_single", "real_multi", "synth_single", "synth_multi"):
                splits[name] = read_split(args.balanced / "images" / name, args.balanced / "labels" / name)
        checkers = {f"{path.parent.parent.name}/{path.parent.name}": path for path in args.box_type}
        detectors = {label: args.runs / run / "weights/best.pt" for label, run in PIPELINE_DETECTORS.items()}
        empty = [row for folder in sorted(p for p in args.empty.iterdir() if p.is_dir())
                 for row in read_split(folder, None)]
        report = evaluate_pipeline(detectors, checkers, splits, empty, imgsz=args.imgsz, device=args.device,
                                   conf=args.conf, threshold=args.check_threshold, tune_on=tune_on)
        report["seed_table"] = seed_table(report, pipeline_recipes(list(checkers)), PIPELINE_SEED_METRICS)
        report["picked_on_val"] = {split: pick_recipe(report["seed_table"], split=split, metric="f1")
                                   for split in tune_on}
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({r: {s: {m: v["median"] for m, v in t.items()} for s, t in by.items()}
                          for r, by in report["seed_table"].items()}, indent=1))
        print("picked on val:", report["picked_on_val"], f"\nWrote {args.output}")
        return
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
