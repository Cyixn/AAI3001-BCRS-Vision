"""Compare barcode-reader variants of detector_app._barcode_detail without editing the app.

    python scripts/evaluate_barcode_reader.py --variants baseline gate2000 tiles

Variants replace detector_app._enlarged_barcodes (the last-resort retry, currently
skipped for crops of 1000 px or more):
  baseline  - the app as is
  gate2000  - enlarge the whole crop when its long side is under 2000 px (2x only above 1000)
  tiles     - crops >= 1000 px: enlarge overlapping 640 px tiles 2x; smaller crops as before

Scored on:
  catalog  - product_catalog.json evidence photos (known values) at several long sides;
             'wrong' counts decoded values that are not the expected barcode
  damaged  - data/raw/damaged-2026-11-14/phone (Pokka 8888196402721, Coke 9551022470490)
  empty    - barcode-free frames at 1280 px: any decode is a false alarm
Time is per _barcode_detail call (CPU).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from bcrs_vision import detector_app  # noqa: E402
from evaluate_barcode_locator import evidence, resized  # noqa: E402

ORIGINAL = detector_app._enlarged_barcodes
DAMAGED = {"pokka": "8888196402721", "coke": "9551022470490"}


def _enlarge(image, scales):
    import zxingcpp
    from PIL import Image
    gray = image.convert("L")
    for scale in scales:
        view = gray.resize((image.width * scale, image.height * scale), Image.Resampling.BICUBIC)
        decoded = detector_app._decode_zxing(view) or detector_app._decode_zxing(
            view, binarizer=zxingcpp.Binarizer.FixedThreshold)
        if decoded:
            for item in decoded:
                item["bbox_xyxy"] = [v / scale for v in item["bbox_xyxy"]]
            return decoded
    return []


def gate2000(image):
    side = max(image.size)
    if side < 1000:
        return ORIGINAL(image)
    return _enlarge(image, (2,)) if side < 2000 else []


def tiles(image, tile=640):
    if max(image.size) < 1000:
        return ORIGINAL(image)
    step = tile // 2
    for y in range(0, max(1, image.height - step), step):
        for x in range(0, max(1, image.width - step), step):
            box = (x, y, min(image.width, x + tile), min(image.height, y + tile))
            decoded = _enlarge(image.crop(box), (2,))
            if decoded:
                for item in decoded:
                    b = item["bbox_xyxy"]
                    item["bbox_xyxy"] = [b[0] + x, b[1] + y, b[2] + x, b[3] + y]
                return decoded
    return []


VARIANTS = {"baseline": ORIGINAL, "gate2000": gate2000, "tiles": tiles}


def timed(image):
    start = time.perf_counter()
    values = [b["value"] for b in detector_app._barcode_detail(image)["barcodes"]]
    return values, time.perf_counter() - start


def score_videos(variants, step, device):
    """Webcam clips (1080p): container crops as the app makes them, read by each variant."""
    import cv2
    from PIL import Image
    from ultralytics import YOLO
    model = YOLO(str(REPO / "runs/detect/mix25negreal-s-seed3003/weights/best.pt"))
    crops = []  # (clip, frame, PIL crop)
    for path in sorted((REPO / "data/raw/single-item-2026-11-06/Video").glob("*.mp4")):
        cap, i = cv2.VideoCapture(str(path)), 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % step == 0:
                h, w = frame.shape[:2]
                for x0, y0, x1, y1 in model.predict(frame, imgsz=640, conf=0.30, device=device, verbose=False)[0].boxes.xyxy.tolist():
                    px, py = 0.07 * (x1 - x0), 0.04 * (y1 - y0)  # detector.js itemCrop padding
                    box = (max(0, int(x0 - px)), max(0, int(y0 - py)), min(w, int(x1 + px)), min(h, int(y1 + py)))
                    rgb = cv2.cvtColor(frame[box[1]:box[3], box[0]:box[2]], cv2.COLOR_BGR2RGB)
                    crops.append((path.stem, i, Image.fromarray(rgb)))
            i += 1
    report = {}
    for name in variants:
        detector_app._enlarged_barcodes = VARIANTS[name]
        clips = {}
        for clip, _, crop in crops:
            values, s = timed(crop)
            c = clips.setdefault(clip, {"crops": 0, "crops_read": 0, "values": {}, "ms": []})
            c["crops"] += 1
            c["crops_read"] += bool(values)
            c["ms"].append(s)
            for v in values:
                c["values"][v] = c["values"].get(v, 0) + 1
        for c in clips.values():
            ms = sorted(c.pop("ms"))
            c["median_ms"], c["p90_ms"] = round(1000 * ms[len(ms) // 2]), round(1000 * ms[int(.9 * len(ms))])
        report[name] = clips
        print(name, "videos", json.dumps(clips), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos-only", action="store_true", help="score only the single-item webcam clips")
    parser.add_argument("--step", type=int, default=3)
    parser.add_argument("--device", default="0")
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS))
    parser.add_argument("--sides", nargs="+", default=["native", "1600", "1280", "1000", "800"])
    parser.add_argument("--empty", type=Path, default=REPO / "data/interim/no-container-frames/holdout")
    parser.add_argument("--output", type=Path, default=REPO / "runs/barcode/reader-variants.json")
    args = parser.parse_args()
    if args.videos_only:
        report = score_videos(args.variants, args.step, args.device)
        out = args.output.with_name(args.output.stem + "-videos.json")
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return
    from PIL import Image, ImageOps

    def load(path):
        with Image.open(path) as opened:
            return ImageOps.exif_transpose(opened).convert("RGB")

    catalog = [(load(p), codes) for p, codes in evidence(REPO / "src/bcrs_vision/product_catalog.json")]
    damaged = [(load(p), DAMAGED["pokka" if int(p.stem) <= 11 else "coke"], p.name)
               for p in sorted((REPO / "data/raw/damaged-2026-11-14/phone").glob("*.jpg"), key=lambda p: int(p.stem))]
    empty = [resized(load(p), 1280)[0] for p in sorted(args.empty.rglob("*")) if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    report = {}
    for name in args.variants:
        detector_app._enlarged_barcodes = VARIANTS[name]
        out = report[name] = {"catalog": {}}
        for side_name in args.sides:
            side = None if side_name == "native" else int(side_name)
            right = wrong = 0
            seconds = []
            for image, codes in catalog:
                values, s = timed(resized(image, side)[0])
                seconds.append(s)
                right += any(v in codes for v in values)
                wrong += any(v not in codes for v in values)
            seconds.sort()
            out["catalog"][side_name] = {"images": len(catalog), "right": right, "wrong": wrong,
                                         "median_ms": round(1000 * seconds[len(seconds) // 2]),
                                         "p90_ms": round(1000 * seconds[int(.9 * len(seconds))])}
            print(name, side_name, out["catalog"][side_name], flush=True)
        rows = []
        for image, code, fname in damaged:
            values, s = timed(image)
            rows.append({"photo": fname, "read": code in values, "other": [v for v in values if v != code], "ms": round(1000 * s)})
        out["damaged"] = rows
        print(name, "damaged read", [r["photo"] for r in rows if r["read"]], "other", [r for r in rows if r["other"]], flush=True)
        hits, seconds = 0, []
        for image in empty:
            values, s = timed(image)
            hits += bool(values)
            seconds.append(s)
        seconds.sort()
        out["empty"] = {"frames": len(empty), "frames_with_decode": hits,
                        "median_ms": round(1000 * seconds[len(seconds) // 2]), "p90_ms": round(1000 * seconds[int(.9 * len(seconds))])}
        print(name, "empty", out["empty"], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
