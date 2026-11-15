"""Compare can checkpoints on the same clean and perturbed PSU validation crops."""
from __future__ import annotations

import argparse
from collections import Counter
import io
import json
from pathlib import Path
import random
import sys

from PIL import Image, ImageFilter, ImageOps
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bcrs_vision.condition_preview import CLASSES, ConditionPreview  # noqa: E402


def crops(image):
    yield "clean", image
    yield "sideways", image.transpose(Image.Transpose.ROTATE_90)
    yield "loose_crop", ImageOps.expand(image, 12, "#52565a")
    yield "soft_blur", image.filter(ImageFilter.GaussianBlur(1))
    yield "heavy_blur", image.filter(ImageFilter.GaussianBlur(2))
    yield "motion_blur", image.filter(ImageFilter.Kernel((5, 5), [0]*10 + [1]*5 + [0]*10, scale=5))
    for size in (96, 80):
        yield f"{size}px", image.resize((size, size), Image.Resampling.BILINEAR)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path, nargs="+")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/external/condition-public/psu/manifest.json")
    parser.add_argument("--per-class", type=int, default=60)
    args = parser.parse_args()
    if args.per_class < 1:
        parser.error("--per-class must be positive")
    torch.set_num_threads(3)
    records = json.loads(args.manifest.read_text(encoding="utf-8"))["records"]
    rng = random.Random(1315)
    sample = []
    for label in CLASSES:
        pool = [r for r in records if r["split"] == "validation" and r["label"] == label]
        if not pool:
            parser.error(f"No validation images for {label}")
        sample.extend(rng.sample(pool, min(args.per_class, len(pool))))

    for weights in args.weights:
        model = ConditionPreview(weights, container_class="metal_can")
        results = {}
        for row in sample:
            with Image.open(ROOT / row["path"]) as image:
                source = image.convert("RGB")
            for name, crop in crops(source):
                buffer = io.BytesIO()
                crop.save(buffer, format="JPEG", quality=85)
                item = model.predict(buffer.getvalue(), [[0, 0, 1, 1]], ["metal_can"])["observations"][0]
                counts = results.setdefault(name, Counter())
                counts[f'{row["label"]} -> {item["label"]}'] += 1
                if "probabilities" not in item:
                    counts[f'quality rejection: {item["reason"]}'] += 1
        print(json.dumps({"weights": str(weights), "validation_images": len(sample), "results": results}, indent=2))


if __name__ == "__main__":
    main()
