"""Add object-free background crops from training photos; preserve all splits.

Rotations, scale variation and mosaic are applied during training. These
negative crops do not substitute for reviewed real-camera negative scenes.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
from PIL import Image


def background_crops(boxes, width, height):
    """Select edge strips disjoint from every annotated object, with a margin."""
    if not boxes:
        return [(0, 0, width, height)]
    margin = max(8, round(min(width, height) * .02))
    left = max(0, int(min(b[0] for b in boxes)) - margin)
    top = max(0, int(min(b[1] for b in boxes)) - margin)
    right = min(width, int(max(b[2] for b in boxes)) + margin)
    bottom = min(height, int(max(b[3] for b in boxes)) + margin)
    candidates = [(0, 0, left, height), (right, 0, width, height),
                  (0, 0, width, top), (0, bottom, width, height)]
    return [b for b in candidates if min(b[2]-b[0], b[3]-b[1]) >= 256]


def build(source: Path, output: Path, review_path: Path):
    source, output = source.resolve(), output.resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError('Source and output must be separate directories')
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Output must be empty: {output}')
    reviewed = json.loads(review_path.read_text())
    if any(row.get("status") != "checked" for row in reviewed):
        raise ValueError("All background crops require a checked review")
    by_source = {}
    for row in reviewed:
        by_source.setdefault(row["source"], []).append(row)
    training_names = {p.name for p in (source / "images" / "train").iterdir()}
    if set(by_source) - training_names:
        raise ValueError("Background reviews must reference training images only")
    crops = []
    counts = {}
    for split in ('train', 'val', 'test'):
        images, labels = output/'images'/split, output/'labels'/split
        images.mkdir(parents=True, exist_ok=True); labels.mkdir(parents=True, exist_ok=True)
        originals = sorted(p for p in (source/'images'/split).iterdir()
                           if p.suffix.lower() in {'.jpg', '.jpeg', '.png'})
        for photo in originals:
            label = source/'labels'/split/(photo.stem+'.txt')
            os.link(photo, images/photo.name); os.link(label, labels/label.name)
            if split != 'train':
                continue
            with Image.open(photo) as image:
                w, h = image.size
                boxes = []
                for line in label.read_text().splitlines():
                    _, x, y, bw, bh = map(float, line.split())
                    boxes.append([(x-bw/2)*w, (y-bh/2)*h, (x+bw/2)*w, (y+bh/2)*h])
                for review in by_source.get(photo.name, []):
                    bounds = tuple(review["bounds"])
                    if bounds not in background_crops(boxes, w, h):
                        raise ValueError(f"Reviewed crop overlaps an annotated object: {photo}")
                    name = Path(review["image"]).stem
                    crop = image.crop(bounds).convert('RGB')
                    crop.thumbnail((1280, 1280))
                    crop.save(images/(name+'.jpg'), quality=95)
                    (labels/(name+'.txt')).write_text('')
                    crops.append({'image': name+'.jpg', 'source': photo.name, 'bounds': bounds})
        counts[split] = len(list(images.iterdir()))
    (output/'dataset.yaml').write_text(f'path: {output}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: plastic_bottle\n  1: metal_can\n')
    (output/'background_sources.json').write_text(json.dumps(crops, indent=2)+'\n')
    return {**counts, 'training_background_crops': len(crops)}

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=Path('data/processed/container-c04-v1'))
    p.add_argument('--output', type=Path, default=Path('data/processed/container-robustness-reviewed-v4'))
    p.add_argument('--review', type=Path, default=Path('data/annotations/container-background-crops-reviewed.json'))
    a=p.parse_args(); print(build(a.source, a.output, a.review))
