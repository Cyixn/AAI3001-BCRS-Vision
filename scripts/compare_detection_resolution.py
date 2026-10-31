"""Compare bulk inference resolutions on existing images, with optional YOLO labels.

No training, downloads or automatic selection. Unlabelled counts are not accuracy.
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from statistics import median

from PIL import Image

from bcrs_vision.detector_app import BULK_IMGSZ_CHOICES, UltralyticsDetector, manifest_weights
from evaluate_container_scanner import CLASSES, match_image


def image_payload(path: Path, mode: str) -> tuple[bytes, tuple[int, int]]:
    with Image.open(path) as source:
        image = source.convert("RGB")
        if mode == "live-step":
            # Match the browser's 1920-edge/JPEG live upload; stills retain pixels.
            image.thumbnail((1920, 1920))
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=94)
            return buffer.getvalue(), image.size
        return path.read_bytes(), image.size


def read_truths(path: Path, size: tuple[int, int]) -> list:
    width, height = size
    truths = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        category, cx, cy, bw, bh = line.split()
        cx, cy, bw, bh = map(float, (cx, cy, bw, bh))
        truths.append((CLASSES[int(category)], [(cx-bw/2)*width, (cy-bh/2)*height,
                                               (cx+bw/2)*width, (cy+bh/2)*height]))
    return truths


def score(truths: list, detections: list[dict]) -> dict:
    """match_image counts plus the truths no detection matched."""
    matched = match_image(truths, detections)
    return {**matched, "missed": len(truths) - matched["correct"]}


def compare(images: Path, weights: Path, *, labels: Path | None = None,
            sizes=(960, 1280), mode="still", repeats=3, device="cpu") -> dict:
    paths = sorted(p for p in images.rglob("*") if p.is_file() and
                   p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    if not paths:
        raise ValueError(f"No images found in {images}. Restore existing team photos first.")
    if repeats < 1 or not sizes or any(size not in BULK_IMGSZ_CHOICES for size in sizes):
        raise ValueError("Use positive repeats and resolutions 640, 960 or 1280")
    if mode not in ("still", "live-step"):
        raise ValueError("Mode must be still or live-step")
    # Require explicit empty label files for negatives; missing labels are not negatives.
    label_paths = {p: labels / p.relative_to(images).with_suffix(".txt") for p in paths} if labels else {}
    for label in label_paths.values():
        if not label.is_file():
            raise ValueError(f"Missing annotation: {label}")
    options = {"bulk": True, "fast": mode == "live-step"}
    if mode == "live-step":
        options["search"] = 0
    runs = []
    for size in sizes:
        detector = UltralyticsDetector(weights, device=device, display_confidence=.30,
                                       bulk_imgsz=size, diagnostics=True)
        warmup, _ = image_payload(paths[0], mode)
        detector.predict(warmup, **options)  # Exclude model warm-up from timings.
        rows = []
        for path in paths:
            payload, dimensions = image_payload(path, mode)
            predictions = [detector.predict(payload, **options) for _ in range(repeats)]
            result = predictions[-1]
            row = {"image": str(path.relative_to(images)), "source_pixels": dimensions,
                   "median_inference_ms": median(r["inference_ms"] for r in predictions),
                   "repeat_counts": [len(r["detections"]) for r in predictions],
                   "detections": result["detections"], "diagnostics": result["diagnostics"]}
            if labels:
                truths = read_truths(label_paths[path], dimensions)
                row.update(truth=len(truths), **score(truths, result["detections"]))
                row["stage_matches"] = {name: score(truths, boxes)
                                        for name, boxes in result["diagnostics"]["stages"].items()}
            rows.append(row)
        summary = {"full_frame_imgsz": size, "images": len(rows),
                   "median_image_inference_ms": median(r["median_inference_ms"] for r in rows)}
        if labels:
            correct = sum(r["correct"] for r in rows)
            truth, extra = sum(r["truth"] for r in rows), sum(r["extra"] for r in rows)
            summary.update(correct=correct, truth=truth, missed=truth-correct, extra=extra,
                           precision=correct/(correct+extra) if correct+extra else None,
                           recall=correct/truth if truth else None,
                           exact_images=sum(r["correct"] == r["truth"] and r["extra"] == 0 for r in rows))
        runs.append({"summary": summary, "rows": rows})
    return {"weights": str(weights), "images_root": str(images), "labelled": labels is not None,
            "mode": mode, "repeats": repeats, "display_confidence": .30,
            "limitations": "Live-step measures search view 0 only, not the full discovery cycle, tracking or browser latency. "
                            "Stills use the complete bulk search. Unlabelled box counts do not measure accuracy. "
                            "Stage boxes are post-model outputs, not neural-network logits.", "runs": runs}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path)
    parser.add_argument("--labels", type=Path, help="YOLO labels with paths matching the images directory")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--sizes", type=int, nargs="+", choices=BULK_IMGSZ_CHOICES, default=[960, 1280])
    parser.add_argument("--mode", choices=("still", "live-step"), default="still")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=Path("runs/detect/resolution-comparison.json"))
    args = parser.parse_args()
    try:
        report = compare(args.images, args.weights or manifest_weights("container"), labels=args.labels,
                         sizes=args.sizes, mode=args.mode, repeats=args.repeats, device=args.device)
    except ValueError as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps([run["summary"] for run in report["runs"]], indent=2))
    print(f"Full report: {args.output}")


if __name__ == "__main__":
    main()
