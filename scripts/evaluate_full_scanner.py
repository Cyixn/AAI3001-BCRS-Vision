"""Score the app's own UltralyticsDetector.predict paths on the balanced test sets and empty frames.

Paths, as the web UI calls them (detector.js always sends batch=1):
  still  - /api/detect?batch=1: bulk detector, discovery views off (photos and captured stills)
  live   - /api/detect?mode=live&batch=1&search=k: main detector, one discovery view per frame.
           Scored per frame, with no client-side tracking; frames are resized to 1280 px at JPEG 0.85
           as the client does, and view k cycles with the image index.
  single - /api/detect (no batch): main detector + box check. Not called by the current UI.

Counts match evaluate_detection_metrics.match_boxes on every displayed box (IoU 0.5).
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from evaluate_detection_metrics import CLASSES, match_boxes, read_split  # noqa: E402
from bcrs_vision.detector_app import UltralyticsDetector, manifest_weights  # noqa: E402


def live_bytes(path: Path) -> bytes:
    from PIL import Image
    with Image.open(path) as image:
        image = image.convert("RGB")
        image.thumbnail((1280, 1280))
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=85)
    return buffer.getvalue()


def score(detector: UltralyticsDetector, rows: list, path_name: str) -> dict:
    totals = {"images": len(rows), "items": 0, "correct": 0, "extra": 0, "missed": 0,
              "wrong_class": 0, "either_class": 0, "images_with_box": 0}
    for index, (image_path, truths) in enumerate(rows):
        if path_name == "live":
            result = detector.predict(live_bytes(image_path), fast=True, bulk=True, search=index)
        else:
            result = detector.predict(image_path.read_bytes(), bulk=path_name == "still")
        # Live frames are downscaled; map boxes back to the labels' full-resolution pixels.
        scale = 1.0
        if path_name == "live":
            from PIL import Image
            with Image.open(image_path) as original:
                scale = original.width / result["width"]
        preds = [(CLASSES.index(d["class_name"]), d["confidence"], [v * scale for v in d["bbox_xyxy"]])
                 for d in result["detections"] if d["class_name"] in CLASSES]
        counts = match_boxes(truths, preds, conf=0.0)
        totals["items"] += len(truths)
        totals["correct"] += sum(counts["tp"])
        totals["extra"] += sum(counts["fp"])
        totals["missed"] += sum(counts["fn"])
        totals["wrong_class"] += counts["wrong_class"]
        totals["either_class"] += counts["either_class_tp"]
        totals["images_with_box"] += bool(preds)
    denominator = 2 * totals["correct"] + totals["extra"] + totals["missed"]
    totals["f1"] = round(2 * totals["correct"] / denominator, 3) if denominator else 0.0
    return totals


def live_sweep(detector: UltralyticsDetector, rows: list) -> dict:
    """Empty frames only: run every discovery view on each frame, as a live session cycles them.

    container-tracks.js confirms a track after 2 hits, so a frame counts as a likely false item
    when 2 or more calls return a box (box overlap between calls is not checked: an upper bound).
    """
    any_box = two_plus = 0
    for path, _ in rows:
        data = live_bytes(path)
        first = detector.predict(data, fast=True, bulk=True, search=0)
        calls = [bool(first["detections"])] + [
            bool(detector.predict(data, fast=True, bulk=True, search=k)["detections"])
            for k in range(1, first["search_views"])]
        any_box += any(calls)
        two_plus += sum(calls) >= 2
    return {"images": len(rows), "frames_any_call_boxed": any_box, "frames_two_plus_calls_boxed": two_plus}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--balanced", type=Path, default=ROOT / "data/processed/container-test-balanced-2026-11-06")
    parser.add_argument("--empty", type=Path, default=ROOT / "data/interim/no-container-frames/holdout")
    parser.add_argument("--weights", type=Path, help="default: manifest container model")
    parser.add_argument("--bulk-weights", type=Path, help="default: manifest container_bulk model")
    parser.add_argument("--box-type", type=Path, help="default: manifest box_type model")
    parser.add_argument("--paths", nargs="+", default=["still", "live", "single"],
                        choices=["still", "live", "single"])
    parser.add_argument("--device", default="0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    weights = args.weights or manifest_weights("container")
    bulk_weights = args.bulk_weights or manifest_weights("container_bulk")
    box_type = args.box_type or manifest_weights("box_type")
    # Same arguments as detector_app.main (confidence 0.10, display 0.30, default bulk imgsz).
    common = {"device": args.device, "confidence": 0.10, "display_confidence": 0.30}
    detectors = {
        "still": lambda: UltralyticsDetector(bulk_weights, still_views=False, **common),
        "live": lambda: UltralyticsDetector(weights, box_type=box_type, **common),
        "single": lambda: UltralyticsDetector(weights, box_type=box_type, **common),
    }
    splits = {name: read_split(args.balanced / "images" / name, args.balanced / "labels" / name)
              for name in ("real_single", "real_multi")}
    splits["empty"] = [row for folder in sorted(p for p in args.empty.iterdir() if p.is_dir())
                       for row in read_split(folder, None)]
    report = {"weights": str(weights), "bulk_weights": str(bulk_weights), "box_type": str(box_type)}
    for path_name in args.paths:
        detector = detectors[path_name]()
        report[path_name] = {split: score(detector, rows, path_name) for split, rows in splits.items()}
        print(path_name, {s: (r["f1"], r["extra"], r["wrong_class"], r["images_with_box"])
                          for s, r in report[path_name].items()}, flush=True)
        if path_name == "live":
            report["live_sweep_empty"] = live_sweep(detector, splits["empty"])
            print("live sweep, empty frames:", report["live_sweep_empty"], flush=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
