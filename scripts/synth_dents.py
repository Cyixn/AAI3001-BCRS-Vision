"""Prototype: paint artificial dents onto intact container photos.

    python scripts/synth_dents.py --count 12 --seed 3001

A dent is a local pinch warp (pixels pulled toward a centre with an elliptical
Gaussian falloff plus low-frequency crinkle noise) followed by directional
shading (one flank darker, the other brighter) and a few soft crease lines.
Each source gets up to three variants: a dent over the BCRS mark box, a dent
over the barcode (OpenCV barcode locator), both "obstructed" -> not eligible,
and one placed clear of both boxes (still eligible).

Sources: reviewed positive deposit-mark close-ups, excluding any image in the
frozen condition holdout. Output is a review contact sheet only; nothing here
is training data yet.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"
SOURCES = DATA / "annotations/deposit-mark-closeups-2026-11-14-review.jsonl"
HOLDOUT = DATA / "annotations/condition-holdout-2026-11-14.jsonl"


def dent(image: np.ndarray, centre, radius: float, rng: np.random.Generator) -> np.ndarray:
    """Pinch + sharp fold line + directional shading inside an elongated Gaussian footprint."""
    h, w = image.shape[:2]
    cx, cy = centre
    angle = rng.uniform(0, np.pi)
    aspect = rng.uniform(1.3, 2.5)  # dents are usually elongated creases
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    dx, dy = xs - cx, ys - cy
    # Rotate into the dent's frame: u along the fold, v across it.
    ca, sa = np.cos(angle), np.sin(angle)
    u = dx * ca + dy * sa
    v = -dx * sa + dy * ca
    bump = np.exp(-((u / (radius * aspect)) ** 2 + (v / radius) ** 2)).astype(np.float32)

    # Fold: the two sides of the crease line slide apart across it (a kink, not a smooth warp),
    # plus a pinch toward the centre and low-frequency crinkle noise.
    small = rng.normal(0, 1, (8, 8, 2)).astype(np.float32)
    noise = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    fold = rng.uniform(0.10, 0.22) * radius * np.tanh(v / (0.06 * radius))
    pinch = rng.uniform(0.15, 0.30)
    map_x = xs + (pinch * dx - fold * sa + noise[..., 0] * radius * 0.08) * bump
    map_y = ys + (pinch * dy + fold * ca + noise[..., 1] * radius * 0.08) * bump
    warped = cv2.remap(image, map_x.astype(np.float32), map_y.astype(np.float32),
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    # Shading: one flank of the fold is turned away from the light (darker), the other toward it.
    side = np.tanh(v / (0.15 * radius)) * rng.choice([-1, 1])
    shade = side * bump * rng.uniform(0.25, 0.45)

    # Crease: a dark line on the fold with a specular highlight just beside it, plus a few
    # secondary wrinkles branching off.
    crease = np.exp(-(v / max(1.5, 0.025 * radius)) ** 2) * bump
    for _ in range(rng.integers(1, 4)):
        a = angle + rng.normal(0, 0.6)
        t = rng.uniform(-1, 1) * radius * aspect * 0.6
        p0 = np.array([cx + t * ca, cy + t * sa])
        p1 = p0 + rng.uniform(0.4, 0.9) * radius * np.array([np.cos(a + np.pi / 2), np.sin(a + np.pi / 2)]) * rng.choice([-1, 1])
        line = np.zeros((h, w), np.float32)
        cv2.line(line, tuple(p0.astype(int)), tuple(p1.astype(int)), 1.0, max(1, int(radius * 0.02)), cv2.LINE_AA)
        crease = np.maximum(crease, cv2.GaussianBlur(line, (0, 0), max(1.0, radius * 0.015)) * bump)
    off = max(1, int(0.04 * radius))
    highlight = np.roll(crease, (int(off * ca), int(-off * sa)), axis=(1, 0))

    out = warped.astype(np.float32) / 255
    out *= (1 + shade)[..., None]
    out *= (1 - 0.6 * crease)[..., None]
    out += 0.45 * highlight[..., None] * rng.uniform(0.5, 1)
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


def barcode_box(image: np.ndarray):
    found, points = cv2.barcode.BarcodeDetector().detect(image)
    if not found:
        return None
    pts = points[0]
    return np.array([pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--seed", type=int, default=3001)
    parser.add_argument("--out", type=Path, default=REPO / "runs/condition-synth-preview")
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)

    held = {json.loads(line)["sha256"] for line in HOLDOUT.open()}
    rows = [json.loads(line) for line in SOURCES.open(encoding="utf-8")]
    rows = [r for r in rows if r["status"] == "positive" and r["boxes_xyxy"] and r["source_sha256"] not in held]
    by_container = {}
    for r in rows:
        by_container.setdefault(r["physical_container_id"], r)  # one image per container
    picks = rng.choice(sorted(by_container), size=args.count, replace=False)

    tiles = []
    for cid in picks:
        r = by_container[cid]
        image = cv2.imread(str(DATA / r["image_path"]))
        assert image.shape[:2] == (r["height"], r["width"]), r["image_path"]
        x0, y0, x1, y1 = r["boxes_xyxy"][0]
        mw, mh = x1 - x0, y1 - y0
        # Work on a view around the mark so dents are a realistic size.
        s = 2.2 * max(mw, mh)
        vx0, vy0 = int(max(0, (x0 + x1) / 2 - s)), int(max(0, (y0 + y1) / 2 - s))
        vx1, vy1 = int(min(image.shape[1], (x0 + x1) / 2 + s)), int(min(image.shape[0], (y0 + y1) / 2 + s))
        view = image[vy0:vy1, vx0:vx1]
        scale = 512 / max(view.shape[:2])
        view = cv2.resize(view, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        box = np.array([x0 - vx0, y0 - vy0, x1 - vx0, y1 - vy0]) * scale
        bar = barcode_box(image)
        bar = None if bar is None else (bar - [vx0, vy0, vx0, vy0]) * scale
        radius = 0.55 * max(box[2] - box[0], box[3] - box[1])

        def centre(b):
            return ((b[0] + b[2]) / 2 + rng.normal(0, radius * .2), (b[1] + b[3]) / 2 + rng.normal(0, radius * .2))

        def clear_of(c, b):  # dent footprint (~1.5 radius) must not touch box b
            return b is None or not (b[0] - 1.5 * radius < c[0] < b[2] + 1.5 * radius and b[1] - 1.5 * radius < c[1] < b[3] + 1.5 * radius)

        variants = [(view, "original"), (dent(view, centre(box), radius, rng), "dent over mark")]
        if bar is not None:
            variants.append((dent(view, centre(bar), radius, rng), "dent over barcode"))
        # Without a located barcode we cannot certify a dent as "clear of it", so no eligible variant.
        for _ in range(200 if bar is not None else 0):
            c = rng.uniform(0, view.shape[1]), rng.uniform(0, view.shape[0])
            if clear_of(c, box) and clear_of(c, bar):
                variants.append((dent(view, c, radius * 0.8, rng), "dent away (eligible)"))
                break
        row = []
        for img, label in variants:
            t = img.copy()
            cv2.rectangle(t, tuple(box[:2].astype(int)), tuple(box[2:].astype(int)), (0, 200, 0), 1)
            if bar is not None:
                cv2.rectangle(t, tuple(bar[:2].astype(int)), tuple(bar[2:].astype(int)), (200, 120, 0), 1)
            cv2.putText(t, f"{cid} {label}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 255), 2)
            row.append(cv2.copyMakeBorder(t, 0, 512 - t.shape[0], 0, 512 - t.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)))
        row += [np.full((512, 512, 3), 255, np.uint8)] * (4 - len(row))
        tiles.append(np.hstack(row))

    args.out.mkdir(parents=True, exist_ok=True)
    half = (len(tiles) + 1) // 2
    for k, chunk in enumerate((tiles[:half], tiles[half:])):
        cv2.imwrite(str(args.out / f"sheet-{k + 1}.jpg"), np.vstack(chunk), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("wrote", args.out)


if __name__ == "__main__":
    main()
