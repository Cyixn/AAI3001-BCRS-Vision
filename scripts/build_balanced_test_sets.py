"""Build matched real and synthetic test sets for one-item and multi-item photos.

Synthetic multi-item scenes are picked to match the real multi-item photos one for one:
the same number of items per photo, and a bottle total as close as the pool allows.
Images and labels are copied; the source datasets are never changed.

  python scripts/build_balanced_test_sets.py
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from build_container_multi_dataset import build_single_scenes

NAMES = {0: "plastic_bottle", 1: "metal_can"}
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


def pick_matching(pool: list[dict], wanted: Counter, *, bottles: int, seed: int = 3001,
                  draws: int = 5000) -> list[dict]:
    """Scenes with the wanted count of photos per item count, bottle total closest to `bottles`."""
    groups = {size: [s for s in pool if s["items"] == size] for size in sorted(wanted)}
    for size, count in wanted.items():
        if len(groups[size]) < count:
            raise ValueError(f"only {len(groups[size])} scenes with {size} items, need {count}")
    rng = random.Random(seed)
    best, best_gap = None, None
    for _ in range(draws):
        picked = [s for size in sorted(wanted) for s in rng.sample(groups[size], wanted[size])]
        gap = abs(sum(s["bottles"] for s in picked) - bottles)
        if best_gap is None or gap < best_gap:
            best, best_gap = picked, gap
        if gap == 0:
            break
    return sorted(best, key=lambda s: s["name"])


def read_set(images: Path, labels: Path) -> list[dict]:
    rows = []
    for label in sorted(labels.glob("*.txt")):
        image = next((images / f"{label.stem}{s}" for s in IMAGE_SUFFIXES if (images / f"{label.stem}{s}").is_file()), None)
        if image is None:
            raise FileNotFoundError(f"no image for {label}")
        classes = [int(line.split()[0]) for line in label.read_text().splitlines() if line.strip()]
        rows.append({"name": label.stem, "image": image, "label": label, "items": len(classes),
                     "bottles": classes.count(0), "cans": classes.count(1)})
    return rows


def summary(rows: list[dict]) -> dict:
    return {"photos": len(rows), "items": sum(r["items"] for r in rows),
            "bottles": sum(r["bottles"] for r in rows), "cans": sum(r["cans"] for r in rows),
            "items_per_photo": dict(sorted(Counter(r["items"] for r in rows).items()))}


def write_set(out: Path, name: str, rows: list[dict]) -> None:
    for kind in ("images", "labels"):
        folder = out / kind / name
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
    for row in rows:
        shutil.copy2(row["image"], out / "images" / name / row["image"].name)
        shutil.copy2(row["label"], out / "labels" / name / row["label"].name)
    (out / f"{name}.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/{name}\nval: images/{name}\ntest: images/{name}\n"
        "names:\n" + "".join(f"  {i}: {n}\n" for i, n in NAMES.items()), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--real-single", type=Path, default=Path("data/processed/container-drive-v2-negatives"))
    parser.add_argument("--extra-real-single", type=Path, nargs="*",
                        default=[Path("data/annotations/single-item-2026-11-06-reviewed")],
                        help="reviewed one-item photos whose products are not in training")
    parser.add_argument("--real-multi", type=Path, default=Path("data/annotations/multi-item-2026-11-05-reviewed"))
    parser.add_argument("--synth-multi", type=Path, default=Path("data/processed/container-multi-v1"))
    parser.add_argument("--empty-frames", type=Path, default=Path("data/interim/no-container-frames/holdout"),
                        help="held-out empty frames used as backgrounds for the synthetic one-item scenes")
    parser.add_argument("--output", type=Path, default=Path("data/processed/container-test-balanced-2026-11-06"))
    parser.add_argument("--seed", type=int, default=3001)
    args = parser.parse_args()

    sets = {name: read_set(root / "images/test", root / "labels/test")
            for name, root in {"real_single": args.real_single, "real_multi": args.real_multi}.items()}
    for extra in args.extra_real_single:
        sets["real_single"] += read_set(extra / "images/test", extra / "labels/test")
    pool = read_set(args.synth_multi / "images/test", args.synth_multi / "labels/test")
    real_multi = sets["real_multi"]
    sets["synth_multi"] = pick_matching(pool, Counter(r["items"] for r in real_multi),
                                        bottles=sum(r["bottles"] for r in real_multi), seed=args.seed)

    # Synthetic twin of the real one-item set: each of its containers pasted once onto an empty frame.
    frames = sorted(args.empty_frames.glob("*/*.jpg"))
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        real_single = scratch / "real_single"
        write_set(real_single, "x", sets["real_single"])
        scenes = build_single_scenes(real_single / "images/x", real_single / "labels/x", frames,
                                     scratch / "images", scratch / "labels", seed=args.seed)
        sets["synth_single"] = read_set(scratch / "images", scratch / "labels")
        args.output.mkdir(parents=True, exist_ok=True)
        for name, rows in sets.items():
            write_set(args.output, name, rows)
    manifest = {"seed": args.seed,
                "sources": {"real_single": [str(args.real_single), *map(str, args.extra_real_single)],
                            "real_multi": str(args.real_multi),
                            "synth_multi": str(args.synth_multi),
                            "synth_single": f"each real_single item pasted once on {args.empty_frames}"},
                "synth_single_scenes": scenes,
                "sets": {name: {**summary(rows), "files": [r["image"].name for r in rows]}
                         for name, rows in sets.items()}}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(json.dumps({name: {k: v for k, v in s.items() if k != "files"} for name, s in manifest["sets"].items()},
                     indent=1))


if __name__ == "__main__":
    main()
