"""Add the reviewed real multi-item train photos to an existing YOLO dataset.

The base dataset is hard-linked unchanged. Real train photos are linked `repeat` times into
train; photos whose layout (the name before the first "-") is in --val-layouts go to val once
instead, so selection can use real multi-item photos. The real test photos are never used.

  python scripts/build_real_multi_mix.py
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

NAMES = {0: "plastic_bottle", 1: "metal_can"}
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


def build_real_mix(base: Path, real: Path, output: Path, *, repeat: int, val_layouts: tuple[str, ...]) -> dict:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output must be empty: {output}")
    counts = {}
    for split in ("train", "val", "test"):
        for kind in ("images", "labels"):
            (output / kind / split).mkdir(parents=True, exist_ok=True)
            for path in (base / kind / split).iterdir():
                os.link(path, output / kind / split / path.name)
    for image in sorted((real / "images/train").iterdir()):
        if image.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        label = real / "labels/train" / f"{image.stem}.txt"
        if image.stem.split("-")[0] in val_layouts:
            names = [("val", f"REALMULTI-{image.stem}")]
        else:
            names = [("train", f"REALMULTI-r{k}-{image.stem}") for k in range(repeat)]
        for split, name in names:
            os.link(image, output / "images" / split / f"{name}{image.suffix}")
            os.link(label, output / "labels" / split / f"{name}.txt")
            counts[split] = counts.get(split, 0) + 1
    (output / "dataset.yaml").write_text(
        f"path: {output.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n"
        + "".join(f"  {k}: {v}\n" for k, v in NAMES.items()), encoding="utf-8")
    report = {"base": str(base), "real": str(real), "repeat": repeat, "val_layouts": list(val_layouts),
              "added_real_images": counts}
    (output / "real_mix.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", type=Path, default=Path("data/processed/container-multi-v1-mix25-neg"))
    parser.add_argument("--real", type=Path, default=Path("data/annotations/multi-item-2026-11-05-reviewed"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/container-multi-v1-mix25-neg-real"))
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--val-layouts", nargs="*", default=["S5"])
    args = parser.parse_args()
    print(json.dumps(build_real_mix(args.base, args.real, args.output, repeat=args.repeat,
                                    val_layouts=tuple(args.val_layouts)), indent=1))


if __name__ == "__main__":
    main()
