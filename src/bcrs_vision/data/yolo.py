from __future__ import annotations

import shutil
from pathlib import Path, PurePosixPath
from typing import Any


CLASS_IDS = {"plastic_bottle": 0, "metal_can": 1}


def export_yolo_dataset(
    records: list[dict[str, Any]], images_root: str | Path, output_dir: str | Path
) -> None:
    images_root = Path(images_root)
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    for split in ("train", "val", "test"):
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    used_names: set[tuple[str, str]] = set()
    for record in records:
        split = record.get("split")
        if split not in {"train", "val", "test"}:
            raise ValueError(f"image {record.get('image_id')} has no valid split")
        source_relative = PurePosixPath(str(record["image_path"]).replace("\\", "/"))
        source = images_root / Path(*source_relative.parts)
        if not source.is_file():
            raise FileNotFoundError(source)
        safe_id = _safe_filename(str(record["image_id"]))
        filename = f"{safe_id}{source.suffix.lower()}"
        key = (split, filename.lower())
        if key in used_names:
            raise ValueError(f"duplicate exported filename: {filename}")
        used_names.add(key)
        shutil.copy2(source, output_dir / "images" / split / filename)
        label_path = output_dir / "labels" / split / f"{safe_id}.txt"
        label_path.write_text(_labels_for_record(record), encoding="utf-8", newline="\n")

    dataset_root = output_dir.resolve().as_posix()
    yaml = (
        f"path: {dataset_root}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: plastic_bottle\n"
        "  1: metal_can\n"
    )
    (output_dir / "dataset.yaml").write_text(yaml, encoding="utf-8", newline="\n")


def _labels_for_record(record: dict[str, Any]) -> str:
    width, height = float(record["width"]), float(record["height"])
    lines: list[str] = []
    for obj in record.get("objects", []):
        class_id = CLASS_IDS[obj["class_name"]]
        x1, y1, x2, y2 = map(float, obj["bbox_xyxy"])
        x_center = ((x1 + x2) / 2) / width
        y_center = ((y1 + y2) / 2) / height
        box_width = (x2 - x1) / width
        box_height = (y2 - y1) / height
        lines.append(
            f"{class_id} {x_center:.8f} {y_center:.8f} {box_width:.8f} {box_height:.8f}"
        )
    return "\n".join(lines) + ("\n" if lines else "")


def _safe_filename(value: str) -> str:
    safe = "".join(character if character.isalnum() or character in "-_" else "_" for character in value)
    if not safe:
        raise ValueError("image_id cannot be converted to a filename")
    return safe
