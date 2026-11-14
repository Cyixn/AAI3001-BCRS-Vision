"""Add empty-hand webcam frames as no-container negatives to the deployed two-class dataset.

Every image of the base dataset is hard-linked unchanged. Each frame of the given clip folders
is added to train with an empty label, three times (`-dup1`, `-dup2`), like the existing
`neg-clip*` frames. Holdout clips (clip6-empty-hands-*) are never added.

  python scripts/build_hand_negatives_dataset.py
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

FRAMES = Path("data/interim/no-container-frames/train")


def build(base: Path, clips: list[str], output: Path, copies: int) -> dict:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output must be empty: {output}")
    for split in ("train", "val", "test"):
        for kind in ("images", "labels"):
            (output / kind / split).mkdir(parents=True, exist_ok=True)
        for image in (base / "images" / split).iterdir():
            os.link(image, output / "images" / split / image.name)
        for label in (base / "labels" / split).iterdir():
            os.link(label, output / "labels" / split / label.name)
    added = {}
    for clip in clips:
        frames = sorted((FRAMES / clip).glob("*.jpg"))
        for frame in frames:
            for k in range(copies):
                stem = f"neg-{clip}-{frame.stem}" + (f"-dup{k}" if k else "")
                os.link(frame, output / "images" / "train" / f"{stem}.jpg")
                (output / "labels" / "train" / f"{stem}.txt").write_text("", encoding="utf-8")
        added[clip] = len(frames)
    (output / "dataset.yaml").write_text(
        (base / "dataset.yaml").read_text(encoding="utf-8").replace(base.resolve().as_posix(), output.resolve().as_posix()),
        encoding="utf-8")
    report = {"base": str(base), "copies": copies, "added_frames": added}
    (output / "hand_negatives.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", type=Path, default=Path("data/processed/container-multi-v1-mix25-neg-real"))
    parser.add_argument("--clips", nargs="+", default=["clip7-empty-hands-0", "clip7-empty-hands-1", "clip7-empty-hands-2"])
    parser.add_argument("--output", type=Path, default=Path("data/processed/container-mix25-neg-real-hands"))
    parser.add_argument("--copies", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(build(args.base, args.clips, args.output, args.copies), indent=1))


if __name__ == "__main__":
    main()
