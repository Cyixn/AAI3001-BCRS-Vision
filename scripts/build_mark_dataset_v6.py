"""Build the v6 BCRS mark dataset: v4 plus small, far-distance copies, half without a mark.

v5 (18-56 px copies, padded, 86% with a mark) learned to call the roundest symbol in a far
crop a mark: the Healthier Choice pyramid next to a barcode passed at 0.84
(docs/experiments/mark-distance-2026-11-14.md). v6 changes:
  - per photo with a mark: --copies shrunken copies, plus as many no-mark copies of the
    largest strip that excludes the mark (barcode and other emblems kept), at the same scale;
  - per no-mark photo: --copies copies; so about half of the small copies hold no mark;
  - the mark is 24-56 px wide; below about 24 px a blurred mark is only a ring;
  - no flat-colour padding; half get blur 0.3-1.2 px and JPEG 60-90.
The v4 originals are reused in place; v4 splits are kept, so the frozen holdout stays out.
"""
from __future__ import annotations

import argparse
import io
import json
import random
from pathlib import Path

from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
V4 = ROOT / "data/processed/deposit-mark-v4"


def exclude_mark(image: Image.Image, boxes: list[list[float]]):
    """The largest strip of the photo that keeps clear of every mark (margin 15% of the
    mark), or None if that strip is under 30% of the photo."""
    w, h = image.size
    px = [[(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h] for cx, cy, bw, bh in boxes]
    m = .15 * max(b[2] - b[0] for b in px)
    x1, y1 = min(b[0] for b in px) - m, min(b[1] for b in px) - m
    x2, y2 = max(b[2] for b in px) + m, max(b[3] for b in px) + m
    strips = [(0, 0, x1, h), (x2, 0, w, h), (0, 0, w, y1), (0, y2, w, h)]
    best = max(strips, key=lambda r: max(0, r[2] - r[0]) * max(0, r[3] - r[1]))
    if max(0, best[2] - best[0]) * max(0, best[3] - best[1]) < .3 * w * h:
        return None
    return image.crop(tuple(round(v) for v in best))


def shrink_copy(image: Image.Image, boxes: list[list[float]], rng: random.Random, mark: float | None = None):
    """boxes are YOLO (cx, cy, w, h) normalised and survive a plain resize. `mark` is the
    mark width (px) a no-mark image is scaled as if it had."""
    w, h = image.size
    if boxes:
        mark = sum(b[2] * w for b in boxes) / len(boxes)
    elif mark is None:  # a no-mark photo: crop sizes as if a mark sat at a typical 8-13% ratio
        mark = rng.uniform(.08, .13) * max(w, h)
    scale = rng.uniform(24, 56) / mark
    small = image.resize((max(16, round(w * scale)), max(16, round(h * scale))), Image.LANCZOS)
    if rng.random() < .5:
        small = small.filter(ImageFilter.GaussianBlur(rng.uniform(.3, 1.2)))
        buffer = io.BytesIO()
        small.save(buffer, "JPEG", quality=rng.randint(60, 90))
        small = Image.open(io.BytesIO(buffer.getvalue())).convert("RGB")
    return small, boxes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/deposit-mark-v6")
    parser.add_argument("--copies", type=int, default=2)
    parser.add_argument("--seed", type=int, default=3001)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    rng = random.Random(args.seed)
    summary = {}
    for split in ("train", "val"):
        images, labels = args.output / "images" / f"{split}_small", args.output / "labels" / f"{split}_small"
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        made = positives = 0
        for path in sorted((V4 / "images" / split).glob("*.jpg")):
            lines = (V4 / "labels" / split / f"{path.stem}.txt").read_text(encoding="utf-8").split("\n")
            boxes = [[float(v) for v in line.split()[1:]] for line in lines if line.strip()]
            with Image.open(path) as opened:
                image = opened.convert("RGB")
            strip = exclude_mark(image, boxes) if boxes else None
            mark = sum(b[2] * image.width for b in boxes) / len(boxes) if boxes else None
            copies = [(shrink_copy(image, boxes, rng), f"{path.stem}_s{k}") for k in range(args.copies)]
            if strip is not None:
                copies += [(shrink_copy(strip, [], rng, mark), f"{path.stem}_x{k}") for k in range(args.copies)]
            for (small, moved), stem in copies:
                small.save(images / f"{stem}.jpg", "JPEG", quality=95)
                (labels / f"{stem}.txt").write_text("".join(
                    f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n" for cx, cy, bw, bh in moved), encoding="utf-8")
                made += 1
                positives += bool(moved)
        summary[f"{split}_small"] = {"images": made, "with_mark": positives}
    v4 = V4.resolve().as_posix()
    (args.output / "dataset.yaml").write_text(
        f"path: {args.output.resolve().as_posix()}\n"
        f"train: [{v4}/images/train, images/train_small]\n"
        f"val: [{v4}/images/val, images/val_small]\n"
        "names:\n  0: bcrs_deposit_mark\n", encoding="utf-8")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
