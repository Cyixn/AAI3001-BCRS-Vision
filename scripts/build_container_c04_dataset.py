"""Build a group-safe bottle/can dataset from the reviewed pilot and C04 boxes."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from bcrs_vision.data.yolo import export_yolo_dataset


HELD_OUT_C04_GROUPS = {"SenchaGreen", "SenchaOrange", "Vida"}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_records(pilot: Path, c04: Path) -> list[dict]:
    records = []
    for item in read_jsonl(pilot):
        if item.get("review_status") != "reviewed":
            raise ValueError(f"Pilot photo is not reviewed: {item['image_id']}")
        record = dict(item)
        record["split"] = "val" if item["collector_id"] == "C02" else "train"
        records.append(record)

    for item in read_jsonl(c04):
        if item.get("pilot_image_id"):
            continue  # The reviewed pilot manifest already contains this photo.
        if item.get("status") != "checked" or not item.get("bbox_xyxy"):
            raise ValueError(f"C04 photo needs a checked box: {item['image_id']}")
        group = item["group"]
        split = "test" if group in HELD_OUT_C04_GROUPS else "train"
        container_id = item.get("container_id") or f"C04-{group}"
        records.append({
            "image_id": item["image_id"],
            "image_path": item["image_path"],
            "width": item["width"],
            "height": item["height"],
            "collector_id": "C04",
            "container_ids": [container_id],
            "session_id": "C04-new-heldout" if split == "test" else "C04-pilot-extension",
            "objects": [{"class_name": item["class_name"],
                         "bbox_xyxy": item["bbox_xyxy"],
                         "container_id": container_id}],
            "review_status": "reviewed",
            "split": split,
        })

    for key in ("container_ids", "session_id"):
        seen = {}
        for record in records:
            values = record[key] if key == "container_ids" else [record[key]]
            for value in values:
                prior = seen.setdefault(value, record["split"])
                if prior != record["split"]:
                    raise ValueError(f"{key} {value} crosses {prior} and {record['split']}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=Path("data/annotations/pilot50-reconciled-reviewed.jsonl"))
    parser.add_argument("--c04", type=Path, default=Path("data/annotations/c04-next-draft.jsonl"))
    parser.add_argument("--images-root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/container-c04-v1"))
    parser.add_argument("--manifest", type=Path, default=Path("data/annotations/container-c04-v1.jsonl"))
    args = parser.parse_args()
    records = build_records(args.pilot, args.c04)
    export_yolo_dataset(records, args.images_root, args.output)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text("".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
                             encoding="utf-8")
    print("images", dict(Counter(record["split"] for record in records)))
    print("classes", {split: dict(Counter(obj["class_name"] for record in records
                                       if record["split"] == split for obj in record["objects"]))
                      for split in ("train", "val", "test")})


if __name__ == "__main__":
    main()
