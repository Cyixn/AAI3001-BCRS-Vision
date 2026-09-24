"""Export a provisional, group-safe Deposit Mark localization dataset."""

from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path, PurePosixPath


def export_mark_dataset(manifest: Path, boxes_file: Path, images_root: Path, output: Path,
                        extra_boxes_file: Path | None = None, extra_images_root: Path | None = None) -> dict:
    records = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line]
    annotation = json.loads(boxes_file.read_text(encoding="utf-8"))
    boxes = annotation["boxes"]
    if annotation["status"] != "assistant_provisional_not_reviewed":
        raise ValueError("unexpected annotation status")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output}")

    # Keep the frozen pilot split except for complete container groups moved to
    # provide at least two mark-positive held-out groups. Never split a container.
    split_overrides = {"C05-001": "test", "C02-007": "test", "C05-003": "val"}
    selected = []
    groups = defaultdict(set)
    for record in records:
        image_id = record["image_id"]
        labels = {obj["attributes"]["deposit_mark_visibility"] for obj in record["objects"]}
        if image_id in boxes:
            if labels != {"visible"}:
                raise ValueError(f"box without reviewed image-level visible label: {image_id}")
        elif "visible" in labels or "unclear" in labels:
            continue  # Never turn an unlocalized/unclear mark into a negative.
        group = tuple(record["container_ids"])
        if len(group) != 1:
            raise ValueError(f"expected one container per image: {image_id}")
        split = split_overrides.get(group[0], record["split"])
        if split not in {"train", "val", "test"}:
            raise ValueError(f"invalid split: {image_id}")
        groups[group[0]].add(split)
        selected.append((record, split))
    if set(boxes) - {record["image_id"] for record, _ in selected}:
        raise ValueError("some mark boxes have no matching image")
    if any(len(splits) != 1 for splits in groups.values()):
        raise ValueError("a physical container appears across splits")
    if not all(any(record["image_id"] in boxes and split == target for record, split in selected)
               for target in ("train", "val", "test")):
        raise ValueError("each split needs a marked positive")

    for split in ("train", "val", "test"):
        (output / "images" / split).mkdir(parents=True)
        (output / "labels" / split).mkdir(parents=True)
    summary = {split: {"images": 0, "positive": 0} for split in ("train", "val", "test")}
    for record, split in selected:
        image_id = record["image_id"]
        relative = PurePosixPath(record["image_path"])
        source = images_root.joinpath(*relative.parts)
        if not source.is_file():
            raise FileNotFoundError(source)
        shutil.copy2(source, output / "images" / split / f"{image_id}{source.suffix.lower()}")
        label = ""
        if image_id in boxes:
            x1, y1, x2, y2 = boxes[image_id]
            width, height = record["width"], record["height"]
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise ValueError(f"invalid mark box: {image_id}")
            label = f"0 {(x1+x2)/(2*width):.8f} {(y1+y2)/(2*height):.8f} {(x2-x1)/width:.8f} {(y2-y1)/height:.8f}\n"
            summary[split]["positive"] += 1
        (output / "labels" / split / f"{image_id}.txt").write_text(label, encoding="utf-8")
        summary[split]["images"] += 1
    if extra_boxes_file is not None:
        if extra_images_root is None:
            raise ValueError("extra images root is required")
        extra = json.loads(extra_boxes_file.read_text(encoding="utf-8"))
        if extra["status"] != "assistant_provisional_not_reviewed":
            raise ValueError("unexpected extra annotation status")
        for item in extra["images"]:
            if groups[item["container_id"]] != {"train"}:
                raise ValueError(f"extra image is not from a training container: {item['path']}")
            relative = PurePosixPath(item["path"])
            source = extra_images_root.joinpath(*relative.parts)
            if not source.is_file():
                raise FileNotFoundError(source)
            from PIL import Image
            with Image.open(source) as im:
                width, height = im.size
            x1, y1, x2, y2 = item["bbox"]
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise ValueError(f"invalid extra box: {item['path']}")
            image_id = f"raw-{source.stem}"
            shutil.copy2(source, output / "images" / "train" / f"{image_id}{source.suffix.lower()}")
            label = f"0 {(x1+x2)/(2*width):.8f} {(y1+y2)/(2*height):.8f} {(x2-x1)/width:.8f} {(y2-y1)/height:.8f}\n"
            (output / "labels" / "train" / f"{image_id}.txt").write_text(label, encoding="utf-8")
            summary["train"]["images"] += 1
            summary["train"]["positive"] += 1
    (output / "dataset.yaml").write_text(
        f"path: {output.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: bcrs_deposit_mark\n",
        encoding="utf-8",
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("boxes", type=Path)
    parser.add_argument("images_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--extra-boxes", type=Path)
    parser.add_argument("--extra-images-root", type=Path)
    args = parser.parse_args()
    print(export_mark_dataset(args.manifest, args.boxes, args.images_root, args.output,
                              args.extra_boxes, args.extra_images_root))


if __name__ == "__main__":
    main()
