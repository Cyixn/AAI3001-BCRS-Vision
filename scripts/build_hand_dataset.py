"""Build the 3-class container dataset (plastic_bottle, metal_can, hand) from the hand review.

Every image of the base dataset is hard-linked unchanged into the same split. A photo checked in
the hand review gets its reviewed label file (containers + hands); REALMULTI-r1/r2 copies take the
review of their r0 copy. Photos that were not queued or were skipped keep their base labels (no hands).

  python scripts/build_hand_dataset.py
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

NAMES = {0: "plastic_bottle", 1: "metal_can", 2: "hand"}


def build(base: Path, draft: Path, reviewed: Path, output: Path) -> dict:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output must be empty: {output}")
    review = json.loads((draft / "review.json").read_text(encoding="utf-8"))["images"]
    statuses = json.loads((reviewed / "status.json").read_text(encoding="utf-8"))
    checked = {(v["source_split"], Path(v["source_name"]).stem): key for key, v in review.items()
               if statuses.get(key, {}).get("status") == "checked"}
    used, counts = set(), {}
    for split in ("train", "val", "test"):
        (output / "images" / split).mkdir(parents=True, exist_ok=True)
        (output / "labels" / split).mkdir(parents=True, exist_ok=True)
        for image in sorted((base / "images" / split).iterdir()):
            os.link(image, output / "images" / split / image.name)
            source = image.stem
            for copy in ("REALMULTI-r1-", "REALMULTI-r2-"):
                if source.startswith(copy):
                    source = "REALMULTI-r0-" + source[len(copy):]
            key = checked.get((split, source))
            if key:
                used.add(key)
                queue_split, name = key.split("/")
                label = reviewed / "labels" / queue_split / f"{name}.txt"
            else:
                label = base / "labels" / split / f"{image.stem}.txt"
            text = label.read_text(encoding="utf-8")
            (output / "labels" / split / f"{image.stem}.txt").write_text(text, encoding="utf-8")
            c = counts.setdefault(split, {"images": 0, "reviewed": 0, "hand_images": 0, "hands": 0})
            hands = sum(line.split()[0] == "2" for line in text.splitlines() if line.strip())
            c["images"] += 1
            c["reviewed"] += bool(key)
            c["hand_images"] += hands > 0
            c["hands"] += hands
    unused = sorted(set(checked.values()) - used)
    if unused:
        raise ValueError(f"reviewed photos not matched to the base dataset: {unused[:5]}")
    (output / "dataset.yaml").write_text(
        f"path: {output.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n"
        + "".join(f"  {k}: {v}\n" for k, v in NAMES.items()), encoding="utf-8")
    report = {"base": str(base), "reviewed": str(reviewed), "checked_reviews": len(checked), "splits": counts}
    (output / "hand_build.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", type=Path, default=Path("data/processed/container-multi-v1-mix25-neg-real"))
    parser.add_argument("--draft", type=Path, default=Path("data/annotations/hand-2026-11-14-draft"))
    parser.add_argument("--reviewed", type=Path, default=Path("data/annotations/hand-2026-11-14-reviewed"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/container-hand-v1"))
    args = parser.parse_args()
    print(json.dumps(build(args.base, args.draft, args.reviewed, args.output), indent=1))


if __name__ == "__main__":
    main()
