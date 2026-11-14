"""Score the BCRS mark detector on the frozen mark holdout, as the scanner runs it.

Each photo is shrunk so its long side is at most S pixels (marks in the close-ups are
far larger than in a live item crop), re-encoded as JPEG 0.98 like the client's crop,
and passed to MarkPreview. "scanner" matches detector_app (1280 px, rotated and split
fallbacks); "plain960" is the setting of the 2026-10-01 evaluation.

A positive photo is found at threshold t when a box at or above t overlaps a truth box
at IoU >= 0.5. A wrong box is one at or above t overlapping no truth box (on any photo).
Thresholds follow container-tracks.js: 0.5 keeps a "possible mark", 0.75 passes it.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bcrs_vision.mark_preview import MarkPreview  # noqa: E402
from bcrs_vision.data.mark_holdout_eval import _iou  # noqa: E402

THRESHOLDS = (0.5, 0.75)
CONFIGS = {"scanner": dict(input_size=1280, rotated_fallback=True, split_fallback=True),
           "plain960": dict(input_size=960)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/annotations/deposit-mark-holdout-2026-11-14.jsonl")
    parser.add_argument("--weights", type=Path, default=ROOT / "runs/detect/deposit-mark-oct1-v3-960/weights/best.pt")
    parser.add_argument("--sizes", type=int, nargs="+", default=[0, 2000, 1000, 640], help="long side; 0 = native")
    parser.add_argument("--device", default="0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line]
    images = []
    for row in rows:
        data = (ROOT / "data" / row["path"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"image changed: {row['path']}")
        # Reviews were drawn on the upright photo, as a browser shows it.
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
        if image.size != (row["width"], row["height"]):
            raise ValueError(f"size differs from review: {row['path']}")
        images.append(image)

    report = {"weights": str(args.weights), "manifest": str(args.manifest), "runs": []}
    for name, config in CONFIGS.items():
        model = MarkPreview(args.weights, confidence=0.25, device=args.device, **config)
        for size in args.sizes:
            per_image = []
            for row, image in zip(rows, images):
                scale = min(1.0, size / max(image.size)) if size else 1.0
                shown = image.resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS)
                buffer = io.BytesIO()
                shown.save(buffer, "JPEG", quality=98)
                marks = model.predict(buffer.getvalue())["marks"]
                truths = [[v * scale for v in box] for box in row["boxes_xyxy"]]
                per_image.append({
                    "image_id": row["image_id"], "group": row["group"], "status": row["status"],
                    "mark_px": [round(b[2] - b[0]) for b in truths],
                    "marks": [{"confidence": m["confidence"],
                               "iou": round(max((_iou(m["bbox_xyxy"], t) for t in truths), default=0.0), 3)}
                              for m in marks],
                })
            widths = sorted(p for r in per_image for p in r["mark_px"])
            summary = {"config": name, "long_side": size or "native", "median_mark_px": widths[len(widths) // 2]}
            for t in THRESHOLDS:
                kept = [[m for m in r["marks"] if m["confidence"] >= t] for r in per_image]
                summary[f"found@{t}"] = sum(r["status"] == "positive" and any(m["iou"] >= .5 for m in k)
                                            for r, k in zip(per_image, kept))
                summary[f"wrong_boxes@{t}"] = sum(m["iou"] < .5 for k in kept for m in k)
                summary[f"negatives_flagged@{t}"] = sum(r["status"] == "negative" and bool(k)
                                                        for r, k in zip(per_image, kept))
            summary["positives"] = sum(r["status"] == "positive" for r in rows)
            summary["negatives"] = len(rows) - summary["positives"]
            print(json.dumps(summary), flush=True)
            report["runs"].append({**summary, "per_image": per_image})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
