"""Add human-confirmed October mark reviews to the C04 experiment dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from PIL import Image


SPLITS = {"train_candidate": "train", "holdout_candidate": "test"}


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def export_oct1_dataset(
    base: Path, groups_path: Path, reviews_path: Path, data_root: Path, output: Path
) -> dict:
    if output.exists():
        raise FileExistsError(output)
    groups = _rows(groups_path)
    reviews = _rows(reviews_path)
    if len(groups) != 18 or len(reviews) != 40:
        raise ValueError("expected 18 product groups and 40 reviewed photos")
    if len({g["group_id"] for g in groups}) != len(groups):
        raise ValueError("duplicate product group")
    if len({g["product"] for g in groups}) != len(groups):
        raise ValueError("product appears in multiple split groups")
    group_by_id = {g["group_id"]: g for g in groups}
    expected = {
        (g["group_id"], photo["name"], photo["id"])
        for g in groups for photo in g["photos"]
    }
    actual = {
        (r["split_group_id"], r["filename"], r["source_drive_id"])
        for r in reviews
    }
    if expected != actual or len(actual) != len(reviews):
        raise ValueError("reviewed photos do not match the frozen intake")
    if sum(g["split_plan"] == "holdout_candidate" for g in groups) != 5:
        raise ValueError("expected five held-out product groups")

    for row in reviews:
        if row.get("review_status") != "reviewed":
            raise ValueError(f"unconfirmed review: {row['filename']}")
        if row["status"] not in {"positive", "negative"}:
            raise ValueError(f"unusable review status: {row['filename']}")
        boxes = row["boxes_xyxy"]
        if bool(boxes) != (row["status"] == "positive"):
            raise ValueError(f"status and boxes differ: {row['filename']}")
        source = data_root / "interim/drive-2026-09-28" / row["filename"]
        image = data_root / row["image_path"]
        if not source.is_file() or not image.is_file():
            raise FileNotFoundError(row["filename"])
        if hashlib.sha256(source.read_bytes()).hexdigest() != row["source_sha256"]:
            raise ValueError(f"source image changed: {row['filename']}")
        with Image.open(image) as opened:
            if opened.size != (row["width"], row["height"]):
                raise ValueError(f"image dimensions changed: {row['filename']}")
        for x1, y1, x2, y2 in boxes:
            if not (0 <= x1 < x2 <= row["width"] and 0 <= y1 < y2 <= row["height"]):
                raise ValueError(f"invalid box: {row['filename']}")
        if group_by_id[row["split_group_id"]]["split_plan"] not in SPLITS:
            raise ValueError(f"unassigned split: {row['filename']}")

    shutil.copytree(base, output)
    for row in reviews:
        split = SPLITS[group_by_id[row["split_group_id"]]["split_plan"]]
        image = data_root / row["image_path"]
        stem = f"oct1-{row['image_id']}"
        target_image = output / "images" / split / f"{stem}.jpg"
        target_label = output / "labels" / split / f"{stem}.txt"
        if target_image.exists() or target_label.exists():
            raise FileExistsError(stem)
        shutil.copy2(image, target_image)
        w, h = row["width"], row["height"]
        target_label.write_text("".join(
            f"0 {(x1+x2)/(2*w):.8f} {(y1+y2)/(2*h):.8f} {(x2-x1)/w:.8f} {(y2-y1)/h:.8f}\n"
            for x1, y1, x2, y2 in row["boxes_xyxy"]
        ), encoding="utf-8")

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
    (output / "oct1_split_groups.json").write_text(
        json.dumps({g["group_id"]: SPLITS[g["split_plan"]] for g in groups}, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("groups_path", type=Path)
    parser.add_argument("reviews_path", type=Path)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(export_oct1_dataset(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
