"""Score barcode locate-and-decode on photo-checked catalog evidence images.

Each evidence image in src/bcrs_vision/product_catalog.json has a known barcode value.
For every image and long-side size, run the app's `_barcode_detail` with the barcode
locator swapped in (`cv2` = the shipped OpenCV locator, or YOLO OBB weights) and count:

  full_frame - ZXing reads the expected value from the whole frame (no locator needed)
  pipeline   - `_barcode_detail` returns the expected value (full frame, located crops, enlarging)
  located    - the locator returns a region containing the barcode centre, where the centre
               is known from a native-resolution ZXing read (images ZXing cannot read are skipped)

Smaller sizes stand in for a more distant barcode. These images were chosen because a person
could read the barcode, so they are biased toward readable codes.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bcrs_vision import detector_app  # noqa: E402

CV2_LOCATOR = detector_app._barcode_regions


def yolo_locator(weights: Path, conf: float, device: str):
    import numpy as np
    from ultralytics import YOLO
    model = YOLO(str(weights))

    def locate(image):
        result = model.predict(np.asarray(image)[:, :, ::-1], conf=conf, device=device, verbose=False)[0]
        if result.obb is None or not len(result.obb):
            return []
        order = result.obb.conf.argsort(descending=True)[:3]
        return [corners.astype("float32") for corners in result.obb.xyxyxyxy[order].cpu().numpy()]
    return locate


def evidence(catalog_path: Path) -> list[tuple[Path, set[str]]]:
    images: dict[Path, set[str]] = {}
    for record in json.loads(catalog_path.read_text(encoding="utf-8")):
        for name in record["evidence_images"]:
            path = ROOT / name
            if path.exists():
                images.setdefault(path, set()).add(record["barcode"])
    return sorted(images.items())


def resized(image, side: int | None):
    if side is None or max(image.size) <= side:
        return image, 1.0
    scale = side / max(image.size)
    return image.resize((round(image.width * scale), round(image.height * scale))), scale


def contains(polygon, point) -> bool:
    import cv2
    return cv2.pointPolygonTest(polygon.reshape(-1, 1, 2), point, False) >= 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--locator", default="cv2", help="'cv2' or a YOLO OBB weights path")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="0")
    parser.add_argument("--sides", nargs="+", default=["native", "1280", "800"])
    parser.add_argument("--catalog", type=Path, default=ROOT / "src/bcrs_vision/product_catalog.json")
    parser.add_argument("--empty", type=Path, help="folder of barcode-free frames: false alarms and locator time")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from PIL import Image, ImageOps

    locate = CV2_LOCATOR if args.locator == "cv2" else yolo_locator(Path(args.locator), args.conf, args.device)
    detector_app._barcode_regions = locate
    rows = evidence(args.catalog)
    report = {"locator": args.locator, "images": len(rows), "sides": {}}
    centres = {}
    for side_name in args.sides:
        side = None if side_name == "native" else int(side_name)
        totals = {"full_frame": 0, "pipeline": 0, "located": 0, "located_of": 0}
        for path, codes in rows:
            with Image.open(path) as opened:
                native = ImageOps.exif_transpose(opened).convert("RGB")
            if path not in centres:
                hits = [b for b in detector_app._decode_zxing(native) if b["value"] in codes]
                box = hits[0]["bbox_xyxy"] if hits else None
                centres[path] = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2) if box else None
            image, scale = resized(native, side)
            totals["full_frame"] += any(b["value"] in codes for b in detector_app._decode_zxing(image))
            detail = detector_app._barcode_detail(image)
            totals["pipeline"] += any(b["value"] in codes for b in detail["barcodes"])
            if centres[path]:
                point = (centres[path][0] * scale, centres[path][1] * scale)
                totals["located_of"] += 1
                totals["located"] += any(contains(p, point) for p in locate(image))
        report["sides"][side_name] = totals
        print(side_name, totals, flush=True)
    if args.empty:
        # Barcode-free frames at the live upload size: any region is a false alarm.
        frames = sorted(p for p in args.empty.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        boxed, seconds = 0, []
        for path in frames:
            with Image.open(path) as opened:
                image, _ = resized(ImageOps.exif_transpose(opened).convert("RGB"), 1280)
            start = time.perf_counter()
            boxed += bool(locate(image))
            seconds.append(time.perf_counter() - start)
        seconds.sort()
        report["empty"] = {"frames": len(frames), "frames_with_region": boxed,
                           "median_ms": round(1000 * seconds[len(seconds) // 2], 1),
                           "p90_ms": round(1000 * seconds[int(0.9 * len(seconds))], 1)}
        print("empty", report["empty"], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
