"""Record every box from every live call, cycling all discovery views over each frame.

For each image this runs what a live session sends: the 1280 px / JPEG 0.85 frame with
`/api/detect?mode=live&batch=1&search=k` for every k. Each displayed box is written with
the call (k), its source view, class, confidence, normalized box, and, for labelled
images, its best IoU with any truth box of either class. Offline analysis of track
confirmation rules reads this file, so the detector runs once.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from evaluate_detection_metrics import read_split  # noqa: E402
from evaluate_full_scanner import live_bytes  # noqa: E402
from bcrs_vision.detector_app import UltralyticsDetector, _box_iou, _view_of, manifest_weights  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--balanced", type=Path, default=ROOT / "data/processed/container-test-balanced-2026-11-06")
    parser.add_argument("--empty", type=Path, default=ROOT / "data/interim/no-container-frames/holdout")
    parser.add_argument("--device", default="0")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, help="default: manifest container model")
    args = parser.parse_args()
    weights = args.weights or manifest_weights("container")
    detector = UltralyticsDetector(weights, box_type=manifest_weights("box_type"), device=args.device,
                                   confidence=0.10, display_confidence=0.30)
    splits = {name: read_split(args.balanced / "images" / name, args.balanced / "labels" / name)
              for name in ("real_single", "real_multi")}
    splits["empty"] = [row for folder in sorted(p for p in args.empty.iterdir() if p.is_dir())
                       for row in read_split(folder, None)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as out:
        for split, rows in splits.items():
            for path, truths in rows:
                data = live_bytes(path)
                first = detector.predict(data, fast=True, bulk=True, search=0)
                from PIL import Image
                with Image.open(path) as original:
                    scale = original.width / first["width"]
                for k in range(first["search_views"]):
                    result = first if k == 0 else detector.predict(data, fast=True, bulk=True, search=k)
                    boxes = []
                    for d in result["detections"]:
                        box = [v * scale for v in d["bbox_xyxy"]]
                        boxes.append({
                            "class_name": d["class_name"], "confidence": d["confidence"],
                            "view": list(_view_of(d)),
                            "box": [round(v / (result["width"] if i % 2 == 0 else result["height"]), 5)
                                    for i, v in enumerate(d["bbox_xyxy"])],
                            "truth_iou": round(max((_box_iou(box, t) for _, t in truths), default=0.0), 3),
                        })
                    out.write(json.dumps({"split": split, "image": path.name, "call": k,
                                          "truths": len(truths), "boxes": boxes}) + "\n")
                print(split, path.name, flush=True)
    print(f"weights {weights}\nWrote {args.output}")


if __name__ == "__main__":
    main()
