"""Add exact quarter-turn views to the container training split only."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from PIL import Image


def rotated_yolo_box(line: str, angle: int) -> str:
    category, x, y, width, height = line.split()
    x, y, width, height = map(float, (x, y, width, height))
    if angle == 90:
        x, y, width, height = y, 1 - x, height, width
    elif angle == 270:
        x, y, width, height = 1 - y, x, height, width
    else:
        raise ValueError(f"Unsupported rotation: {angle}")
    return f"{category} {x:.8f} {y:.8f} {width:.8f} {height:.8f}"


def build(source: Path, output: Path) -> dict[str, int]:
    source = source.resolve()
    output = output.resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Source and output must be separate directories")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output must be empty: {output}")
    counts: dict[str, int] = {}
    for split in ("train", "val", "test"):
        image_dir = source / "images" / split
        label_dir = source / "labels" / split
        output_images = output / "images" / split
        output_labels = output / "labels" / split
        output_images.mkdir(parents=True, exist_ok=True)
        output_labels.mkdir(parents=True, exist_ok=True)
        images = sorted(path for path in image_dir.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"})
        for image_path in images:
            label_path = label_dir / f"{image_path.stem}.txt"
            if not label_path.is_file():
                raise FileNotFoundError(label_path)
            os.link(image_path, output_images / image_path.name)
            os.link(label_path, output_labels / label_path.name)
            if split != "train":
                continue
            labels = [line for line in label_path.read_text().splitlines() if line.strip()]
            with Image.open(image_path) as image:
                for angle in (90, 270):
                    suffix = f"__rot{angle}"
                    rotated = image.convert("RGB").rotate(angle, expand=True)
                    rotated.save(output_images / f"{image_path.stem}{suffix}.jpg", quality=95)
                    (output_labels / f"{image_path.stem}{suffix}.txt").write_text(
                        "\n".join(rotated_yolo_box(line, angle) for line in labels) + "\n",
                        encoding="utf-8",
                    )
        counts[split] = len(images) * (3 if split == "train" else 1)
    (output / "dataset.yaml").write_text(
        f"path: {output.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: plastic_bottle\n  1: metal_can\n",
        encoding="utf-8",
    )
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/processed/container-c04-v1"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/container-c04-rot90-v2"))
    args = parser.parse_args()
    print(build(args.source, args.output))


if __name__ == "__main__":
    main()
