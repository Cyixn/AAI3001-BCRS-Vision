"""Add first-pass C04 mark boxes to a new, container-grouped close-up dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from PIL import Image


# C04 pilot views 03–08 show the same three containers as the C04 queue.
# Move their entire groups before adding marked views for training.
PILOT_TO_TRAIN = ("C04-P50-03", "C04-P50-04", "C04-P50-05", "C04-P50-06",
                  "C04-P50-07", "C04-P50-08")
C04_SPLITS = {
    "C04-001": "test", "C04-002": "train", "C04-003": "train",
    "C04-004": "train", "C04-005": "test",
    "C04-006-provisional": "train", "C04-007-provisional": "train",
    "C04-008-provisional": "val",
}


def export_c04_dataset(base: Path, manifest: Path, images_root: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(output)
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line]
    if len({row["image_id"] for row in rows}) != len(rows):
        raise ValueError("duplicate C04 image ID")
    groups = {row["split_group_id"] for row in rows}
    if groups != set(C04_SPLITS):
        raise ValueError(f"unexpected C04 groups: {groups ^ set(C04_SPLITS)}")
    for row in rows:
        if row["physical_container_ids"] != [row["split_group_id"]]:
            raise ValueError(f"container and split group differ: {row['image_id']}")
        if row["status"] not in {"positive", "negative"}:
            raise ValueError(f"unreviewed image: {row['image_id']}")
        boxes = row["boxes_xyxy"]
        if bool(boxes) != (row["status"] == "positive"):
            raise ValueError(f"status and boxes differ: {row['image_id']}")
        source = images_root / row["image_path"]
        if not source.is_file():
            raise FileNotFoundError(source)
        if hashlib.sha256(source.read_bytes()).hexdigest() != row["source_sha256"]:
            raise ValueError(f"source image changed: {row['image_id']}")
        with Image.open(source) as image:
            if image.size != (row["width"], row["height"]):
                raise ValueError(f"image dimensions changed: {row['image_id']}")
        for x1, y1, x2, y2 in boxes:
            if not (0 <= x1 < x2 <= row["width"] and 0 <= y1 < y2 <= row["height"]):
                raise ValueError(f"invalid box: {row['image_id']}")

    shutil.copytree(base, output)
    for stem in PILOT_TO_TRAIN:
        for kind in ("images", "labels"):
            matches = list((output / kind / "test").glob(f"{stem}.*"))
            if len(matches) != 1:
                raise ValueError(f"expected one old pilot file: {kind}/{stem}")
            shutil.move(str(matches[0]), output / kind / "train" / matches[0].name)

    for row in rows:
        split = C04_SPLITS[row["split_group_id"]]
        source = images_root / row["image_path"]
        stem = f"c04-{row['image_id']}"
        target_image = output / "images" / split / f"{stem}{source.suffix.lower()}"
        target_label = output / "labels" / split / f"{stem}.txt"
        if target_image.exists() or target_label.exists():
            raise FileExistsError(stem)
        shutil.copy2(source, target_image)
        w, h = row["width"], row["height"]
        label = "".join(
            f"0 {(x1+x2)/(2*w):.8f} {(y1+y2)/(2*h):.8f} {(x2-x1)/w:.8f} {(y2-y1)/h:.8f}\n"
            for x1, y1, x2, y2 in row["boxes_xyxy"]
        )
        target_label.write_text(label, encoding="utf-8")

    summary = {}
    for split in ("train", "val", "test"):
        labels = list((output / "labels" / split).glob("*.txt"))
        images = list((output / "images" / split).iterdir())
        if {p.stem for p in labels} != {p.stem for p in images}:
            raise ValueError(f"images and labels differ in {split}")
        summary[split] = {
            "images": len(images),
            "positive": sum(bool(p.read_text(encoding="utf-8").strip()) for p in labels),
            "boxes": sum(len(p.read_text(encoding="utf-8").splitlines()) for p in labels),
        }
    (output / "dataset.yaml").write_text(
        f"path: {output.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: bcrs_deposit_mark\n",
        encoding="utf-8",
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (output / "c04_split_groups.json").write_text(
        json.dumps(C04_SPLITS, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("images_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(export_c04_dataset(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
