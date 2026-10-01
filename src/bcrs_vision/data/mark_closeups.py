"""Combine the frozen pilot mark set with reviewed, container-grouped close-ups."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from PIL import Image

from bcrs_vision.data.mark_dataset import export_mark_dataset


# These whole physical-container groups are held out. All other reviewed
# close-ups are training examples. The old pilot exporter keeps its own
# complete-container val/test split.
NEW_SPLITS = {"DM-001": "test", "DM-009": "val"}


def export_closeup_dataset(
    pilot_manifest: Path,
    pilot_boxes: Path,
    images_root: Path,
    closeup_manifest: Path,
    output: Path,
) -> dict:
    summary = export_mark_dataset(pilot_manifest, pilot_boxes, images_root, output)
    rows = [json.loads(line) for line in closeup_manifest.read_text(encoding="utf-8").splitlines() if line]
    groups: dict[str, str] = {}
    physical_groups: dict[str, str] = {}
    source_ids: set[str] = set()
    for row in rows:
        image_id = row["image_id"]
        group = row["split_group_id"]
        split = NEW_SPLITS.get(group, "train")
        if group in groups and groups[group] != split:
            raise ValueError(f"split leakage for {group}")
        groups[group] = split
        for physical_id in row["physical_container_ids"]:
            prior_group = physical_groups.setdefault(physical_id, group)
            if prior_group != group:
                raise ValueError(f"physical container crosses groups: {physical_id}")
        if row["source_drive_id"] in source_ids:
            raise ValueError(f"duplicate Drive image: {image_id}")
        source_ids.add(row["source_drive_id"])
        source = images_root / row["image_path"]
        if not source.is_file():
            raise FileNotFoundError(source)
        with Image.open(source) as im:
            if im.size != (row["width"], row["height"]):
                raise ValueError(f"image dimensions differ from annotation: {image_id}")
        if row["status"] not in {"positive", "negative"}:
            raise ValueError(f"unreviewed status: {image_id}")
        boxes = row["boxes_xyxy"]
        if (row["status"] == "positive") != bool(boxes):
            raise ValueError(f"status and boxes differ: {image_id}")
        labels = []
        for x1, y1, x2, y2 in boxes:
            w, h = row["width"], row["height"]
            if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
                raise ValueError(f"invalid mark box: {image_id}")
            labels.append(f"0 {(x1+x2)/(2*w):.8f} {(y1+y2)/(2*h):.8f} {(x2-x1)/w:.8f} {(y2-y1)/h:.8f}\n")
        target = f"closeup-{image_id}"
        shutil.copy2(source, output / "images" / split / f"{target}{source.suffix.lower()}")
        (output / "labels" / split / f"{target}.txt").write_text("".join(labels), encoding="utf-8")
        summary[split]["images"] += 1
        summary[split]["positive"] += bool(boxes)
        summary[split]["boxes"] = summary[split].get("boxes", 0) + len(boxes)

    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (output / "closeup_split_groups.json").write_text(json.dumps(groups, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot_manifest", type=Path)
    parser.add_argument("pilot_boxes", type=Path)
    parser.add_argument("images_root", type=Path)
    parser.add_argument("closeup_manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(export_closeup_dataset(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
