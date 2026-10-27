"""Add one container box per public image using the project's YOLO container detector.

The public photos show one small container on grass or a floor and ship without boxes.
The folder label (can / bottle) is kept; the detector only supplies where the container is,
taking its most confident box of either class. Images with no box get ``bbox_xyxy: null``
and are dropped by ``public_records``. These are unreviewed, train-only boxes.
"""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/external/drinking-waste/manifest.json"))
    parser.add_argument("--weights", type=Path, default=Path("runs/detect/pilot50-yolo26n-seed3001/weights/best.pt"))
    parser.add_argument("--confidence", type=float, default=0.15)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    found = 0
    for r in manifest["records"]:
        result = model.predict(r["path"], conf=args.confidence, imgsz=640, device=args.device, verbose=False)[0]
        if len(result.boxes):
            best = int(result.boxes.conf.argmax())
            r["bbox_xyxy"] = [round(v, 1) for v in result.boxes.xyxy[best].tolist()]
            r["box_confidence"] = round(float(result.boxes.conf[best]), 3)
            found += 1
        else:
            r["bbox_xyxy"] = None
    manifest["boxes"] = {"weights": str(args.weights), "confidence": args.confidence, "found": found,
                         "total": len(manifest["records"]), "reviewed": False}
    args.manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    labels = {}
    for r in manifest["records"]:
        key = (r["label"], r["bbox_xyxy"] is not None)
        labels[key] = labels.get(key, 0) + 1
    print(manifest["boxes"], labels)


if __name__ == "__main__":
    main()
