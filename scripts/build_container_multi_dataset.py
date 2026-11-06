"""Build multi-item container scenes by pasting cut-out containers onto backgrounds.

Every labelled photo in the source dataset holds one container. This script cuts each
container out (GrabCut inside its box, rounded-box fallback), augments it (scale,
tilt or lying down, lighting, blur) and pastes 2-8 of them onto a background, with a
soft shadow. Items and backgrounds never cross splits:

- train scenes: source train items on train no-container frames or train photos
- val/test scenes: source val/test items on held-out frames or val/test photos

Output train and val also hold the unchanged source images, so one dataset.yaml
retrains on both. Output test holds only the new scenes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

NAMES = {0: "plastic_bottle", 1: "metal_can"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
# Close-up crops fill the frame, so there is no background to cut them out from.
SKIP_PREFIXES = ("LOGO-", "neg-")
FRAME_DIRS = {
    "train": ["train/clip1-person", "train/clip3-room", "train/clip4-dim-room"],
    "val": ["holdout/clip2-person", "holdout/clip5-dim-room"],
    "test": ["holdout/clip2-person", "holdout/clip5-dim-room"],
}
MAX_EDGE = 1920
MAX_OVERLAP = 0.25  # share of either box another pasted box may cover


def read_boxes(label_path: Path, width: int, height: int) -> list[tuple[int, list[float]]]:
    boxes = []
    for line in label_path.read_text().splitlines():
        if line.strip():
            category, x, y, w, h = line.split()
            x, y, w, h = float(x) * width, float(y) * height, float(w) * width, float(h) * height
            boxes.append((int(category), [x - w / 2, y - h / 2, x + w / 2, y + h / 2]))
    return boxes


def yolo_line(category: int, box: list[float], width: int, height: int) -> str:
    x0, y0, x1, y1 = box
    return (f"{category} {(x0 + x1) / 2 / width:.8f} {(y0 + y1) / 2 / height:.8f} "
            f"{(x1 - x0) / width:.8f} {(y1 - y0) / height:.8f}")


def alpha_box(alpha: np.ndarray) -> list[float] | None:
    ys, xs = np.nonzero(alpha > 127)
    if len(xs) == 0:
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def overlap_ok(box: list[float], others: list[list[float]], limit: float = MAX_OVERLAP) -> bool:
    for other in others:
        w = min(box[2], other[2]) - max(box[0], other[0])
        h = min(box[3], other[3]) - max(box[1], other[1])
        if w <= 0 or h <= 0:
            continue
        inter = w * h
        area = lambda b: (b[2] - b[0]) * (b[3] - b[1])
        if inter > limit * area(box) or inter > limit * area(other):
            return False
    return True


def shrink(image: Image.Image, max_edge: int = MAX_EDGE) -> tuple[Image.Image, float]:
    scale = min(1.0, max_edge / max(image.size))
    if scale < 1:
        image = image.resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS)
    return image, scale


def cut_out(image: Image.Image, box: list[float]) -> tuple[Image.Image, str]:
    """Return an RGBA crop of the box whose alpha is the container's mask."""
    rgb = np.asarray(image.convert("RGB"))
    height, width = rgb.shape[:2]
    x0, y0, x1, y1 = [round(v) for v in box]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(width, x1), min(height, y1)
    bw, bh = x1 - x0, y1 - y0
    pad_x, pad_y = round(bw * 0.15), round(bh * 0.15)
    cx0, cy0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
    cx1, cy1 = min(width, x1 + pad_x), min(height, y1 + pad_y)
    crop = np.ascontiguousarray(rgb[cy0:cy1, cx0:cx1, ::-1])
    rect = (x0 - cx0, y0 - cy0, bw, bh)
    has_margin = rect[0] > 2 or rect[1] > 2 or cx1 - x1 > 2 or cy1 - y1 > 2
    mask = None
    if has_margin and bw > 8 and bh > 8:
        grab = np.zeros(crop.shape[:2], np.uint8)
        try:
            cv2.grabCut(crop, grab, rect, np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64),
                        4, cv2.GC_INIT_WITH_RECT)
            fg = np.isin(grab, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
            fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
            count, parts, stats, _ = cv2.connectedComponentsWithStats(fg)
            if count > 1:
                fg = (parts == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
                # Fill holes: shiny or clear parts of a container are still the container.
                contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                fg = cv2.drawContours(np.zeros_like(fg), contours, -1, 1, cv2.FILLED)
                inside = fg[rect[1]:rect[1] + bh, rect[0]:rect[0] + bw]
                ys, xs = np.nonzero(inside)
                share = inside.mean()
                # A good cut fills most of the box and spans nearly its full width and height.
                if 0.5 <= share <= 0.98 and np.ptp(xs) >= 0.7 * bw and np.ptp(ys) >= 0.7 * bh:
                    mask = inside * 255
        except cv2.error:
            mask = None
    kind = "grabcut"
    if mask is None:
        kind = "rounded_box"
        shape = Image.new("L", (bw, bh), 0)
        ImageDraw.Draw(shape).rounded_rectangle((0, 0, bw - 1, bh - 1), radius=round(min(bw, bh) * 0.2), fill=255)
        mask = np.asarray(shape)
    item = Image.fromarray(rgb[y0:y1, x0:x1]).convert("RGBA")
    item.putalpha(Image.fromarray(mask.astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2)))
    return item, kind


def augment(item: Image.Image, target_height: float, rng: random.Random) -> Image.Image:
    scale = target_height / item.height
    item = item.resize((max(4, round(item.width * scale)), max(4, round(item.height * scale))), Image.LANCZOS)
    # No mirroring: it reverses label text, and Ultralytics already flips during training.
    angle = rng.uniform(-12, 12) if rng.random() < 0.8 else rng.choice((90, 270)) + rng.uniform(-10, 10)
    item = item.rotate(angle, resample=Image.BICUBIC, expand=True)
    alpha = item.getchannel("A")
    rgb = item.convert("RGB")
    rgb = ImageEnhance.Brightness(rgb).enhance(rng.uniform(0.75, 1.25))
    rgb = ImageEnhance.Contrast(rgb).enhance(rng.uniform(0.8, 1.2))
    rgb = ImageEnhance.Color(rgb).enhance(rng.uniform(0.85, 1.15))
    if rng.random() < 0.3:
        rgb = rgb.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.2)))
    rgb.putalpha(alpha)
    return rgb.crop(alpha.getbbox())


def paste(canvas: Image.Image, item: Image.Image, x: int, y: int, rng: random.Random) -> None:
    shadow_alpha = item.getchannel("A").point(lambda v: v * 0.35).filter(ImageFilter.GaussianBlur(6))
    offset = round(item.height * rng.uniform(0.01, 0.04))
    canvas.paste(Image.new("RGB", item.size, (0, 0, 0)), (x + offset, y + offset), shadow_alpha)
    canvas.paste(item, (x, y), item)


def list_items(source: Path, split: str) -> tuple[list[dict], list[dict]]:
    """Return (cut-out sources, real photos usable as backgrounds) for one split."""
    items, photos = [], []
    for image_path in sorted((source / "images" / split).iterdir()):
        if image_path.suffix.lower() not in IMAGE_SUFFIXES or image_path.name.startswith(SKIP_PREFIXES):
            continue
        with Image.open(image_path) as image:
            width, height = image.size
        boxes = read_boxes(source / "labels" / split / f"{image_path.stem}.txt", width, height)
        if len(boxes) != 1:
            continue
        record = {"path": image_path, "category": boxes[0][0], "box": boxes[0][1]}
        items.append(record)
        x0, y0, x1, y1 = record["box"]
        # Plain product shots make poor scenes, and a close-up leaves no room to paste.
        if not image_path.name.startswith("KAGGLE-") and (x1 - x0) * (y1 - y0) <= 0.35 * width * height:
            photos.append(record)
    return items, photos


def build_scene(background: dict, pool: list[dict], cutouts: dict, rng: random.Random) -> tuple[Image.Image, list, list]:
    if background.get("photo"):
        canvas, scale = shrink(Image.open(background["path"]).convert("RGB"))
        boxes = [[v * scale for v in background["box"]]]
        categories = [background["category"]]
        base_height = boxes[0][3] - boxes[0][1]
        heights = (0.6 * base_height, min(1.2 * base_height, 0.5 * canvas.height))
        wanted = rng.randint(1, 6)
    else:
        canvas, _ = shrink(Image.open(background["path"]).convert("RGB"))
        boxes, categories = [], []
        heights = (0.12 * canvas.height, 0.45 * canvas.height)
        wanted = rng.randint(2, 8)
    # Frames share names (f0000.jpg) across clips, so keep the clip folder.
    sources = [background["path"].name if background.get("photo")
               else f"{background['path'].parent.name}/{background['path'].name}"]
    choices = [item for item in pool if item["path"] != background["path"]]
    for item in rng.sample(choices, min(wanted, len(choices))):
        patch = augment(cutouts[item["path"]][0], rng.uniform(*heights), rng)
        if patch.width >= canvas.width or patch.height >= canvas.height:
            continue
        local = alpha_box(np.asarray(patch.getchannel("A")))
        for _ in range(40):
            x, y = rng.randint(0, canvas.width - patch.width), rng.randint(0, canvas.height - patch.height)
            box = [x + local[0], y + local[1], x + local[2], y + local[3]]
            if overlap_ok(box, boxes):
                paste(canvas, patch, x, y, rng)
                boxes.append(box)
                categories.append(item["category"])
                sources.append(item["path"].name)
                break
    return canvas, list(zip(categories, boxes)), sources


def build_single_scenes(images: Path, labels: Path, frames: list[Path], out_images: Path, out_labels: Path,
                        seed: int) -> list[dict]:
    """Paste every one-item photo's container once onto an empty frame: a synthetic twin of a real set."""
    rng = random.Random(seed)
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, label in enumerate(sorted(labels.glob("*.txt"))):
        path = next(images / f"{label.stem}{s}" for s in (".jpg", ".jpeg", ".png") if (images / f"{label.stem}{s}").is_file())
        with Image.open(path) as image:
            small, scale = shrink(image.convert("RGB"), 1600)
            [(category, box)] = read_boxes(label, *image.size)
        item = {"path": path, "category": category}
        cutouts = {path: cut_out(small, [v * scale for v in box])}
        placed = []
        while len(placed) != 1:  # retry if the drawn size did not fit the frame
            frame = rng.choice(frames)
            canvas, placed, _ = build_scene({"path": frame}, [item], cutouts, rng)
        name = f"SINGLE-test-{index:05d}"
        canvas.save(out_images / f"{name}.jpg", quality=rng.randint(85, 95))
        (out_labels / f"{name}.txt").write_text(yolo_line(*placed[0], canvas.width, canvas.height) + "\n",
                                                encoding="utf-8")
        rows.append({"image": f"{name}.jpg", "item": path.name, "cutout": cutouts[path][1],
                     "background": f"{frame.parent.name}/{frame.name}"})
    return rows


def link_split(source: Path, output: Path, split: str) -> int:
    count = 0
    for folder, suffix in (("images", None), ("labels", ".txt")):
        for path in (source / folder / split).iterdir():
            if suffix is None and path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            os.link(path, output / folder / split / path.name)
            count += folder == "images"
    return count


def build(source: Path, frames: Path, output: Path, scenes: dict[str, int], seed: int) -> dict:
    source, output = source.resolve(), output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output must be empty: {output}")
    rng = random.Random(seed)
    report = {"source": str(source), "seed": seed, "scenes": {}, "copied_source_images": {},
              "boxes": Counter(), "items_per_scene": {}, "cutouts": Counter()}
    used, hashes = {}, {}
    for split in ("train", "val", "test"):
        for folder in ("images", "labels"):
            (output / folder / split).mkdir(parents=True, exist_ok=True)
        items, photos = list_items(source, split)
        if len(items) < 2:
            raise ValueError(f"{split}: need at least 2 single-box items, found {len(items)}")
        cutouts = {}
        for item in items:
            with Image.open(item["path"]) as image:
                small, scale = shrink(image.convert("RGB"), 1600)
            cutouts[item["path"]] = cut_out(small, [v * scale for v in item["box"]])
            report["cutouts"][f"{split}/{cutouts[item['path']][1]}"] += 1
        frame_paths = [path for folder in FRAME_DIRS[split] for path in sorted((frames / folder).glob("*.jpg"))]
        backgrounds = [{"path": path} for path in frame_paths] + [dict(photo, photo=True) for photo in photos]
        if not backgrounds:
            raise ValueError(f"{split}: no backgrounds")
        if split != "test":
            report["copied_source_images"][split] = link_split(source, output, split)
        per_scene = Counter()
        with (output / f"scenes-{split}.jsonl").open("w", encoding="utf-8") as log:
            for index in range(scenes[split]):
                labels = []
                while len(labels) < 2:  # a scene with one item is not a multi-item scene
                    canvas, labels, sources = build_scene(rng.choice(backgrounds), items, cutouts, rng)
                name = f"MULTI-{split}-{index:05d}"
                canvas.save(output / "images" / split / f"{name}.jpg", quality=rng.randint(85, 95))
                (output / "labels" / split / f"{name}.txt").write_text(
                    "".join(yolo_line(c, b, canvas.width, canvas.height) + "\n" for c, b in labels), encoding="utf-8")
                for category, _ in labels:
                    report["boxes"][f"{split}/{NAMES[category]}"] += 1
                per_scene[len(labels)] += 1
                log.write(json.dumps({"image": f"{name}.jpg", "boxes": len(labels), "sources": sources}) + "\n")
                used.setdefault(split, set()).update(sources)
        hashes[split] = {hashlib.sha256(item["path"].read_bytes()).hexdigest() for item in items}
        report["scenes"][split] = scenes[split]
        report["items_per_scene"][split] = dict(sorted(per_scene.items()))
    pairs = (("train", "val"), ("train", "test"))
    leaks = [f"{a}/{b}: {sorted(used[a] & used[b])[:5]}" for a, b in pairs if used[a] & used[b]]
    leaks += [f"{a}/{b}: {len(hashes[a] & hashes[b])} identical item images" for a, b in pairs
              if hashes[a] & hashes[b]]
    if leaks:
        raise RuntimeError(f"Source images shared across splits: {leaks}")
    report["leak_checks"] = "passed"
    report["boxes"], report["cutouts"] = dict(report["boxes"]), dict(report["cutouts"])
    (output / "dataset.yaml").write_text(
        f"path: {output.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n"
        + "".join(f"  {k}: {v}\n" for k, v in NAMES.items()), encoding="utf-8")
    (output / "build_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def contact_sheet(output: Path, split: str, count: int, path: Path) -> None:
    """Draw labelled boxes on the first scenes of a split, for a visual check."""
    tiles = []
    for image_path in sorted((output / "images" / split).glob("MULTI-*.jpg"))[:count]:
        image = Image.open(image_path).convert("RGB")
        draw = ImageDraw.Draw(image)
        for category, box in read_boxes(output / "labels" / split / f"{image_path.stem}.txt", *image.size):
            draw.rectangle(box, outline=(255, 60, 60) if category else (60, 160, 255), width=5)
        image.thumbnail((480, 480))
        tiles.append(image)
    sheet = Image.new("RGB", (480 * 4, 480 * ((len(tiles) + 3) // 4)), "white")
    for index, tile in enumerate(tiles):
        sheet.paste(tile, (480 * (index % 4), 480 * (index // 4)))
    sheet.save(path, quality=88)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=Path("data/processed/container-drive-v2-negatives"))
    parser.add_argument("--frames", type=Path, default=Path("data/interim/no-container-frames"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/container-multi-v1"))
    parser.add_argument("--train-scenes", type=int, default=1200)
    parser.add_argument("--val-scenes", type=int, default=60)
    parser.add_argument("--test-scenes", type=int, default=150)
    parser.add_argument("--seed", type=int, default=3001)
    parser.add_argument("--preview", type=Path, help="write a contact sheet of test scenes here")
    args = parser.parse_args()
    report = build(args.source, args.frames, args.output,
                   {"train": args.train_scenes, "val": args.val_scenes, "test": args.test_scenes}, args.seed)
    print(json.dumps(report, indent=2))
    if args.preview:
        contact_sheet(args.output.resolve(), "test", 16, args.preview)


if __name__ == "__main__":
    main()
