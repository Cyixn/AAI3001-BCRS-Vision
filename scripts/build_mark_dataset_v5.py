"""Build the v5 BCRS mark dataset: v4 plus small, far-distance copies.

At arm's length a mark is about 20-50 px wide in a webcam container crop, and the
scanner letterboxes that crop up to 1280 px (docs/experiments/mark-distance-2026-11-14.md).
For every v4 photo (with or without a mark) this adds --copies shrunken copies:
  - the mark is 18-56 px wide (no-mark photos: the same range of crop sizes);
  - half the copies are padded with the photo's mean colour so the mark is 6-10% of
    the long side, as on a whole-can crop;
  - half get webcam-like softening: Gaussian blur 0.3-1.2 px and JPEG 60-90.
Round emblems around the mark (halal logos, pictograms) stay unlabelled, so they become
small-size negatives too. The v4 originals are reused in place; v4 splits are kept, so
the frozen holdout stays out. Val gets copies as well, so epoch choice rewards small marks.
"""
from __future__ import annotations

import argparse
import io
import json
import random
from pathlib import Path

from PIL import Image, ImageFilter, ImageStat

ROOT = Path(__file__).resolve().parents[1]
V4 = ROOT / "data/processed/deposit-mark-v4"


def shrink_copy(image: Image.Image, boxes: list[list[float]], rng: random.Random):
    """boxes are YOLO (cx, cy, w, h) normalised; returns the new image and boxes."""
    w, h = image.size
    width = rng.uniform(18, 56)
    if boxes:
        mark = sum(b[2] * w for b in boxes) / len(boxes)
        scale = width / mark
    else:  # a no-mark crop the size it would be with a mark at a typical 8-13% ratio
        scale = width / rng.uniform(.08, .13) / max(w, h)
    small = image.resize((max(16, round(w * scale)), max(16, round(h * scale))), Image.LANCZOS)
    sw, sh = small.size
    pixel = [[cx * sw, cy * sh, bw * sw, bh * sh] for cx, cy, bw, bh in boxes]
    if rng.random() < .5:
        grow = max(1.0, width / rng.uniform(.06, .10) / max(sw, sh))
        canvas = Image.new("RGB", (round(sw * grow), round(sh * grow)),
                           tuple(round(v) for v in ImageStat.Stat(small).mean))
        ox, oy = (canvas.width - sw) // 2, (canvas.height - sh) // 2
        canvas.paste(small, (ox, oy))
        pixel = [[cx + ox, cy + oy, bw, bh] for cx, cy, bw, bh in pixel]
        small = canvas
    if rng.random() < .5:
        small = small.filter(ImageFilter.GaussianBlur(rng.uniform(.3, 1.2)))
        buffer = io.BytesIO()
        small.save(buffer, "JPEG", quality=rng.randint(60, 90))
        small = Image.open(io.BytesIO(buffer.getvalue())).convert("RGB")
    cw, ch = small.size
    return small, [[cx / cw, cy / ch, bw / cw, bh / ch] for cx, cy, bw, bh in pixel]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/deposit-mark-v5")
    parser.add_argument("--copies", type=int, default=3)
    parser.add_argument("--seed", type=int, default=3001)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    rng = random.Random(args.seed)
    summary = {}
    for split in ("train", "val"):
        (args.output / "images" / f"{split}_small").mkdir(parents=True)
        (args.output / "labels" / f"{split}_small").mkdir(parents=True)
        made = positives = 0
        for path in sorted((V4 / "images" / split).glob("*.jpg")):
            lines = (V4 / "labels" / split / f"{path.stem}.txt").read_text(encoding="utf-8").split("\n")
            boxes = [[float(v) for v in line.split()[1:]] for line in lines if line.strip()]
            with Image.open(path) as opened:
                image = opened.convert("RGB")
            for k in range(args.copies):
                small, moved = shrink_copy(image, boxes, rng)
                stem = f"{path.stem}_s{k}"
                small.save(args.output / "images" / f"{split}_small" / f"{stem}.jpg", "JPEG", quality=95)
                (args.output / "labels" / f"{split}_small" / f"{stem}.txt").write_text("".join(
                    f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n" for cx, cy, bw, bh in moved), encoding="utf-8")
                made += 1
                positives += bool(boxes)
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
