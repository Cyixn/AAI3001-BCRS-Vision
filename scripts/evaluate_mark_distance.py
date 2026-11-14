"""How small can a BCRS mark get before the scanner's mark detector misses it?

    python scripts/evaluate_mark_distance.py --device 0 --output runs/mark-distance/<name>.json

Part A, holdout sweep. Each photo in the frozen mark holdout is shrunk so its mark is
W pixels wide (W = --widths), approximating a container held further from the webcam.
A holdout close-up frames roughly a container's height around the mark, so the shrunken
photo stands in for the live container crop. No-mark photos are shrunk to the median
size of the mark photos at the same W. "webcam" adds mild blur and JPEG 85 before the
client's own JPEG 0.98 re-encode, a rough stand-in for a 1080p webcam.

Part B, live false marks. Container crops (as in evaluate_damaged_set.py) from webcam
frames of the Pokka can, which carries no BCRS mark: every mark is false.

A mark is found at threshold t when a box >= t overlaps the truth at IoU >= 0.5.
Thresholds follow container-tracks.js: 0.5 keeps a "possible mark", 0.75 passes it.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import statistics
import sys
from pathlib import Path

import cv2
from PIL import Image, ImageFilter, ImageOps, ImageStat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bcrs_vision.data.mark_holdout_eval import _iou  # noqa: E402
from bcrs_vision.mark_preview import MarkPreview  # noqa: E402

THRESHOLDS = (0.5, 0.75)
CONTAINER_WEIGHTS = ROOT / "runs/detect/mix25negreal-s-seed3003/weights/best.pt"
WEBCAM = ROOT / "data/raw/damaged-2026-11-14/webcam"
# Pokka-only stretches (the Pokka can has no mark): all of video 1, video 2 from frame 1150.
POKKA = [("WIN_20261114_16_36_58_Pro.mp4", 0), ("WIN_20261114_16_37_47_Pro.mp4", 1150)]


def encode(image: Image.Image, webcam: bool) -> bytes:
    if webcam:
        image = image.filter(ImageFilter.GaussianBlur(0.7))
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=85)
        image = Image.open(io.BytesIO(buffer.getvalue())).convert("RGB")
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=98)
    return buffer.getvalue()


def load_holdout(manifest: Path):
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line]
    images = []
    for row in rows:
        # Close-up review rows point at an upright review copy; their hash is of the Drive
        # original, so only the size check below applies to them.
        row.setdefault("path", row.get("image_path"))
        data = (ROOT / "data" / row["path"]).read_bytes()
        if "sha256" in row and hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"image changed: {row['path']}")
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
        if image.size != (row["width"], row["height"]):
            raise ValueError(f"size differs from review: {row['path']}")
        # Keep memory down; every tested mark width stays below the mark at 2400 px.
        keep = min(1.0, 2400 / max(image.size))
        if keep < 1:
            image = image.resize((round(image.width * keep), round(image.height * keep)), Image.LANCZOS)
            row["boxes_xyxy"] = [[v * keep for v in box] for box in row["boxes_xyxy"]]
        images.append(image)
    return rows, images


def holdout_sweep(model, rows, images, widths, webcam, ratio=None):
    out = []
    for width in widths:
        scales = {}
        for row, image in zip(rows, images):
            if row["status"] == "positive":
                scales[row["image_id"]] = width / statistics.median(b[2] - b[0] for b in row["boxes_xyxy"])
        long_side = width / ratio if ratio else statistics.median(max(i.size) * scales[r["image_id"]]
                                      for r, i in zip(rows, images) if r["image_id"] in scales)
        per_image = []
        for row, image in zip(rows, images):
            scale = scales.get(row["image_id"], long_side / max(image.size))
            shown = image.resize((max(16, round(image.width * scale)), max(16, round(image.height * scale))),
                                 Image.LANCZOS)
            offset = (0, 0)
            if ratio:
                # Widen the view around the photo so the mark is `ratio` of the crop's
                # long side, as on a whole-can crop; the border is the photo's mean colour.
                grow = max(1.0, width / ratio / max(shown.size))
                canvas = Image.new("RGB", (round(shown.width * grow), round(shown.height * grow)),
                                   tuple(round(v) for v in ImageStat.Stat(shown).mean))
                offset = ((canvas.width - shown.width) // 2, (canvas.height - shown.height) // 2)
                canvas.paste(shown, offset)
                shown = canvas
            marks = model.predict(encode(shown, webcam))["marks"]
            truths = [[v * scale + offset[i % 2] for i, v in enumerate(box)] for box in row["boxes_xyxy"]]
            per_image.append({"image_id": row["image_id"], "status": row["status"],
                              "crop_px": list(shown.size),
                              "marks": [{"confidence": m["confidence"],
                                         "iou": round(max((_iou(m["bbox_xyxy"], t) for t in truths), default=0.0), 3)}
                                        for m in marks]})
        summary = {"mark_px": width, "crop_long_side": round(long_side)}
        for t in THRESHOLDS:
            kept = [[m for m in r["marks"] if m["confidence"] >= t] for r in per_image]
            summary[f"found@{t}"] = sum(r["status"] == "positive" and any(m["iou"] >= .5 for m in k)
                                        for r, k in zip(per_image, kept))
            summary[f"wrong@{t}"] = sum(m["iou"] < .5 for k in kept for m in k)
            summary[f"neg_flagged@{t}"] = sum(r["status"] == "negative" and bool(k) for r, k in zip(per_image, kept))
        summary["true_conf"] = sorted(round(max((m["confidence"] for m in r["marks"] if m["iou"] >= .5), default=0), 2)
                                      for r in per_image if r["status"] == "positive")
        out.append({**summary, "per_image": per_image})
        print(json.dumps({k: v for k, v in summary.items()}), flush=True)
    return out


def video_crops(videos, device, step, shrink=1.0):
    from ultralytics import YOLO
    containers = YOLO(str(CONTAINER_WEIGHTS))
    for path, start in videos:
        name = Path(path).name
        capture = cv2.VideoCapture(str(path))
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if index >= start and index % step == 0:
                if shrink != 1:  # the same camera, container further away
                    frame = cv2.resize(frame, None, fx=1 / shrink, fy=1 / shrink, interpolation=cv2.INTER_AREA)
                h, w = frame.shape[:2]
                result = containers.predict(frame, imgsz=640, conf=0.30, device=device, verbose=False)[0]
                for x0, y0, x1, y1 in result.boxes.xyxy.tolist():
                    px, py = 0.07 * (x1 - x0), 0.04 * (y1 - y0)
                    box = [max(0, int(x0 - px)), max(0, int(y0 - py)), min(w, int(x1 + px)), min(h, int(y1 + py))]
                    crop = frame[box[1]:box[3], box[0]:box[2]]
                    if min(crop.shape[:2]) >= 16:
                        yield f"{name}#{index}", box, Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            index += 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, default=ROOT / "runs/detect/deposit-mark-oct1-v3-960/weights/best.pt")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/annotations/deposit-mark-holdout-2026-11-14.jsonl")
    parser.add_argument("--widths", type=int, nargs="+", default=[16, 20, 24, 32, 40, 48, 64, 85])
    parser.add_argument("--input-size", type=int, default=1280)
    parser.add_argument("--min-input-size", type=int, help="MarkPreview min_input_size (no upscaling past it)")
    parser.add_argument("--no-fallbacks", action="store_true", help="plain pass, no rotated/split retries")
    parser.add_argument("--webcam", action="store_true", help="add blur + JPEG 85 to the shrunken photo")
    parser.add_argument("--pokka-step", type=int, default=6, help="0 skips the live false-mark check")
    parser.add_argument("--ratio", type=float, help="mark width / crop long side; default keeps the photo's own")
    parser.add_argument("--pokka-shrink", type=float, default=1.0, help="downscale Pokka frames by this factor first")
    parser.add_argument("--videos", type=Path, nargs="+", help="unlabelled videos: report every crop with a mark "
                        ">= 0.5 (saved under <output stem>-crops/) for checking by eye; replaces the Pokka check")
    parser.add_argument("--device", default="0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    fallbacks = not args.no_fallbacks
    model = MarkPreview(args.weights, confidence=0.25, input_size=args.input_size, device=args.device,
                        rotated_fallback=fallbacks, split_fallback=fallbacks,
                        min_input_size=args.min_input_size)
    rows, images = load_holdout(args.manifest)
    report = {"weights": str(args.weights), "input_size": args.input_size, "min_input_size": args.min_input_size, "fallbacks": fallbacks,
              "webcam": args.webcam, "holdout": holdout_sweep(model, rows, images, args.widths, args.webcam, args.ratio),
              "ratio": args.ratio, "pokka_shrink": args.pokka_shrink}
    if args.pokka_step:
        videos = [(v, 0) for v in args.videos] if args.videos else [(WEBCAM / n, s) for n, s in POKKA]
        saved = args.output.parent / f"{args.output.stem}-crops"
        crops, flagged = 0, []
        for source, box, crop in video_crops(videos, args.device, args.pokka_step, args.pokka_shrink):
            crops += 1
            marks = model.predict(encode(crop, False))["marks"]
            best = max(marks, key=lambda m: m["confidence"], default=None)
            if best and best["confidence"] >= min(THRESHOLDS):
                flagged.append({"source": source, "crop_box": box, "crop_px": list(crop.size),
                                "confidence": best["confidence"], "mark_box": best["bbox_xyxy"]})
                if args.videos:
                    saved.mkdir(parents=True, exist_ok=True)
                    crop.save(saved / f"{source.replace('#', '_f')}_{best['confidence']:.2f}.jpg")
        report["pokka" if not args.videos else "videos"] = {"crops": crops, **{f"crops_flagged@{t}": sum(f["confidence"] >= t for f in flagged)
                                              for t in THRESHOLDS}, "flagged": flagged}
        print(json.dumps({k: v for k, v in report["pokka" if not args.videos else "videos"].items()
                          if k != "flagged"}), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
