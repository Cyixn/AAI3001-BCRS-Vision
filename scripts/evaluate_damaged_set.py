"""Run the scanner's mark detector and barcode reader on the curated damaged set.

    python scripts/evaluate_damaged_set.py --device 0

Inputs: data/raw/damaged-2026-11-14/phone/*.jpg and webcam/*.mp4 (every --step-th frame).
Like the live scanner, the readers run on padded container crops, not the whole
frame. Containers come from the scanner's container model (640 px, conf 0.30),
a simplification of the app's tiled/rotated detector.
Output: runs/damaged-set-readers/records.jsonl, one row per photo or frame with
one item per container crop: marks (bbox in crop + confidence) and decoded
barcodes. With --can-condition-weights, also score each crop as a known can
to isolate shape inference from detector type errors. These are diagnostic
scores, not the result of browser routing or tracking.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))
from check_dent_readability import MARK_WEIGHTS, read  # noqa: E402

SET = REPO / "data/raw/damaged-2026-11-14"
CONTAINER_WEIGHTS = REPO / "runs/detect/mix25negreal-s-seed3003/weights/best.pt"  # scanner-mark-v4 container model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--step", type=int, default=6)
    parser.add_argument("--input", type=Path, default=SET, help="Folder with phone/ and webcam/ inputs")
    parser.add_argument("--out", type=Path, default=REPO / "runs/damaged-set-readers")
    parser.add_argument("--can-condition-weights", type=Path)
    args = parser.parse_args()
    photos = sorted((args.input / "phone").glob("*.jpg"))
    videos = sorted((args.input / "webcam").glob("*.mp4"))
    if not photos and not videos:
        parser.error(f"No phone JPGs or webcam MP4s found under {args.input}")
    if args.step < 1:
        parser.error("--step must be positive")
    from bcrs_vision.mark_preview import MarkPreview
    from bcrs_vision.detector_app import _barcode_detail
    mark_model = MarkPreview(MARK_WEIGHTS, input_size=1280, rotated_fallback=True, split_fallback=True, device=args.device)
    condition = None
    if args.can_condition_weights:
        from bcrs_vision.condition_preview import ConditionPreview
        condition = ConditionPreview(args.can_condition_weights, container_class="metal_can")

    def frames():
        for p in photos:
            yield f"phone/{p.name}", None, cv2.imread(str(p))
        for p in videos:
            cap = cv2.VideoCapture(str(p))
            i = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if i % args.step == 0:
                    yield f"webcam/{p.name}", i, frame
                i += 1

    from ultralytics import YOLO
    containers = YOLO(str(CONTAINER_WEIGHTS))

    def crops(image):
        """Like the live app: detector boxes, padded 7% x / 4% y (detector.js itemCrop)."""
        h, w = image.shape[:2]
        result = containers.predict(image, imgsz=640, conf=0.30, device=args.device, verbose=False)[0]
        for (x0, y0, x1, y1), cls, conf in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(), result.boxes.conf.tolist()):
            px, py = 0.07 * (x1 - x0), 0.04 * (y1 - y0)
            box = [max(0, int(x0 - px)), max(0, int(y0 - py)), min(w, int(x1 + px)), min(h, int(y1 + py))]
            yield result.names[int(cls)], round(conf, 3), box, image[box[1]:box[3], box[0]:box[2]]

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "records.jsonl").open("w", encoding="utf-8") as f:
        for n, (source, frame_index, image) in enumerate(frames()):
            items = []
            for name, conf, box, crop in crops(image):
                marks, codes = read(crop, 1.0, mark_model, _barcode_detail)
                items.append({"class": name, "confidence": conf, "box": box,
                              "marks": [[round(v, 1) for v in m[:4]] + [round(m[4], 3)] for m in marks],
                              "barcodes": [{"value": v, "bbox": [round(x, 1) for x in b]} for v, b in codes]})
                if condition is not None:
                    ok, encoded = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 98])
                    if ok:
                        items[-1]["condition_as_can"] = condition.predict(
                            encoded.tobytes(), [[0, 0, 1, 1]], ["metal_can"]
                        )["observations"][0]
            f.write(json.dumps({"source": source, "frame": frame_index,
                                "width": image.shape[1], "height": image.shape[0], "items": items}) + "\n")
            if n % 25 == 0:
                print(n, source, frame_index, [(i["class"], len(i["marks"]), [b["value"] for b in i["barcodes"]]) for i in items], flush=True)


if __name__ == "__main__":
    main()
