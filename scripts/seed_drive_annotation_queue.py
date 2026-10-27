"""Stage unlabelled Drive container photos for the annotation workbench.

Writes a queue in the workbench's format. Model boxes are suggestions only and
no class is pre-filled. Product groups are provisional: a CNN-NNN folder names
one container; otherwise photos taken within a minute in one folder share a
group, named by its barcode when exactly one is decoded. Photos without a
capture time share one group per collector until the team sorts them.
Likely cans come first, one photo per group before any second photo.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageOps

from bcrs_vision.data.manifest import write_manifest

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
SKIP_FOLDERS = {"BCRS_Logo_Collation (Close-Up)"}  # mark close-ups, not whole containers
BURST_SECONDS = 60
CONTAINER_FOLDER = re.compile(r"C\d{2}-\d{3}")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def labelled_names(annotations: Path) -> set[str]:
    """Basenames that already carry a container box in any annotation file."""
    names = set()
    for path in annotations.glob("*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("objects") or record.get("class_name"):
                names.add(Path(record.get("image_path") or record["filename"]).name.lower())
    return names


def taken_at(path: Path, image: Image.Image) -> datetime | None:
    stamp = image.getexif().get_ifd(0x8769).get(36867) or image.getexif().get(306)
    if stamp:
        return datetime.strptime(stamp, "%Y:%m:%d %H:%M:%S")
    return None


def read_barcode(image: Image.Image) -> str | None:
    import zxingcpp

    codes = {item.text for item in zxingcpp.read_barcodes(image) if item.text.isdigit()}
    return codes.pop() if len(codes) == 1 else None


def collect(drive_root: Path, labelled: set[str]) -> list[dict]:
    photos, seen_hashes = [], set()
    for path in sorted(drive_root.rglob("*")):
        relative = path.relative_to(drive_root)
        if path.suffix.lower() not in IMAGE_SUFFIXES or relative.parts[0] in SKIP_FOLDERS:
            continue
        digest = sha256(path)
        if path.name.lower() in labelled or digest in seen_hashes:
            seen_hashes.add(digest)
            continue
        seen_hashes.add(digest)
        with Image.open(path) as opened:
            upright = ImageOps.exif_transpose(opened)  # browser and YOLO both show this orientation
            photos.append({
                "path": path,
                "folder": relative.parent.as_posix(),
                "collector": relative.parts[0][:3],
                "width": upright.width,
                "height": upright.height,
                "time": taken_at(path, opened),
                "barcode": read_barcode(upright.convert("RGB")),
            })
    return photos


def assign_groups(photos: list[dict]) -> None:
    """Over-merging is the safe error: it can never split one product across splits."""
    by_folder = defaultdict(list)
    for photo in photos:
        container_folder = Path(photo["folder"]).name
        if CONTAINER_FOLDER.fullmatch(container_folder):  # e.g. C01-S01/C01-003 is one container
            photo.update(group=container_folder, group_source="container_folder", mixed_barcodes=False)
        elif photo["time"] is None:  # e.g. WhatsApp copies: no capture time, keep them together
            photo.update(group=f"{photo['collector']}-no-capture-time", group_source="no_capture_time",
                         mixed_barcodes=False)
        else:
            by_folder[photo["folder"]].append(photo)
    burst_index = 0
    for folder_photos in by_folder.values():
        folder_photos.sort(key=lambda p: (p["time"] is None, p["time"] or datetime.min, p["path"].name))
        bursts, previous = [], None
        for photo in folder_photos:
            gap = (photo["time"] - previous).total_seconds() if photo["time"] and previous else None
            if not bursts or gap is None or gap > BURST_SECONDS:
                bursts.append([])
            bursts[-1].append(photo)
            previous = photo["time"]
        for burst in bursts:
            burst_index += 1
            codes = {p["barcode"] for p in burst if p["barcode"]}
            name = f"bc-{codes.pop()}" if len(codes) == 1 else f"{burst[0]['collector']}-t{burst_index:03d}"
            for photo in burst:
                photo.update(group=name, mixed_barcodes=len(codes) > 1,
                             group_source="barcode" if name.startswith("bc-") else "time_burst")


def predict(photos: list[dict], weights: Path, device: str) -> None:
    from ultralytics import YOLO

    model = YOLO(str(weights))
    for photo in photos:
        boxes = model.predict(str(photo["path"]), conf=0.10, device=device, verbose=False)[0].boxes
        ranked = sorted(boxes, key=lambda b: float(b.conf.item()), reverse=True)
        photo["boxes"] = len([b for b in ranked if float(b.conf.item()) >= 0.25])
        photo["can_hint"] = "Cans" in photo["folder"] or any(model.names[int(b.cls.item())] == "metal_can" for b in ranked)
        top = ranked[0] if ranked else None
        photo["suggestion"] = ([round(float(v), 1) for v in top.xyxy[0].tolist()], round(float(top.conf.item()), 3)) if top else None


def ordered(photos: list[dict]) -> list[dict]:
    """Likely-can groups first; within each tier, one photo per group per round."""
    groups = defaultdict(list)
    for photo in photos:
        groups[photo["group"]].append(photo)
    can_groups = {name for name, items in groups.items() if any(p["can_hint"] for p in items)}
    result = []
    for tier in (sorted(can_groups), sorted(set(groups) - can_groups)):
        for round_index in range(max((len(groups[g]) for g in tier), default=0)):
            result.extend(groups[g][round_index] for g in tier if round_index < len(groups[g]))
    return result


def build_records(photos: list[dict], images_root: Path) -> list[dict]:
    records = []
    for index, photo in enumerate(photos, 1):
        hints = []
        if photo["boxes"] > 1:
            hints.append(f"Model saw {photo['boxes']} possible containers: box one, note the rest or skip.")
        if photo["mixed_barcodes"]:
            hints.append("Burst has several barcodes: check the product group.")
        suggestion = photo["suggestion"]
        records.append({
            "image_id": f"DRIVE-1026-{index:03d}",
            "image_path": photo["path"].relative_to(images_root).as_posix(),
            "filename": photo["path"].name,
            "group": photo["group"],
            "group_source": photo["group_source"],
            "collector_id": photo["collector"],
            "width": photo["width"],
            "height": photo["height"],
            "status": "pending",
            "class_name": None,
            "bbox_xyxy": suggestion[0] if suggestion else None,
            "box_origin": "model_suggestion" if suggestion else "none",
            "suggestion_confidence": suggestion[1] if suggestion else None,
            "attributes": {},
            "pilot_image_id": None,
            "container_id": None,
            "session_id": None,
            "notes": " ".join(hints),
        })
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, default=Path("data/interim/drive-2026-10-26"))
    parser.add_argument("--images-root", type=Path, default=Path("data"))
    parser.add_argument("--annotations", type=Path, default=Path("data/annotations"))
    parser.add_argument("--weights", type=Path, default=Path("runs/detect/pilot50-yolo26n-seed3001/weights/best.pt"))
    parser.add_argument("--device", default="0")
    parser.add_argument("--output", type=Path, default=Path("data/annotations/drive-2026-10-26-queue.jsonl"))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Queue already exists; refusing to overwrite reviews: {args.output}")
    photos = collect(args.drive_root, labelled_names(args.annotations))
    assign_groups(photos)
    predict(photos, args.weights, args.device)
    records = build_records(ordered(photos), args.images_root)
    write_manifest(records, args.output)
    groups = {r["group"] for r in records}
    can_first = sum(1 for p in photos if p["can_hint"])
    print(f"Staged {len(records)} photos in {len(groups)} provisional groups "
          f"({dict(Counter(r['group_source'] for r in records))}); "
          f"{can_first} likely cans queued first -> {args.output}")


if __name__ == "__main__":
    main()
