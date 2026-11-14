"""Convert the ArTe-Lab 1D barcode masks into a 1-class YOLO OBB dataset.

Source: "1d_barcode_extended_plain.zip" from
http://artelab.dista.uninsubria.it/downloads/datasets/barcode/hough_barcode_1d/hough_barcode_1d.html
(Zamberletti, Gallo, Albertini, "Robust Angle Invariant 1D Barcode Detection", ACPR 2013).
Each mask component becomes one oriented box (cv2.minAreaRect), matching the rotated
polygon the OpenCV locator returns. Splits are grouped by the date prefix of the file name
so shots from one session never straddle splits.
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
MIN_AREA = 100  # pixels; drops stray mask specks


def obb_lines(mask_path: Path) -> list[str]:
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    height, width = mask.shape
    contours, _ = cv2.findContours((mask > 127).astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lines = []
    for contour in contours:
        if cv2.contourArea(contour) < MIN_AREA:
            continue
        corners = cv2.boxPoints(cv2.minAreaRect(contour))
        coords = [f"{min(max(x / width, 0), 1):.6f} {min(max(y / height, 0), 1):.6f}" for x, y in corners]
        lines.append("0 " + " ".join(coords))
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path,
                        default=ROOT / "data/external/artelab-hough-1d/1d_barcode_extended_plain")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/barcode-artelab-v1")
    parser.add_argument("--seed", type=int, default=3001)
    args = parser.parse_args()

    images = sorted((args.source / "Original").glob("*.png"))
    sessions = sorted({path.stem[:8] for path in images})
    random.Random(args.seed).shuffle(sessions)
    cut_val, cut_test = round(0.70 * len(sessions)), round(0.85 * len(sessions))
    split_of = {s: "train" if i < cut_val else "val" if i < cut_test else "test" for i, s in enumerate(sessions)}

    counts = {"train": [0, 0], "val": [0, 0], "test": [0, 0]}
    for image in images:
        mask = args.source / "Detection" / image.name
        if not mask.exists():
            continue
        split = split_of[image.stem[:8]]
        for kind in ("images", "labels"):
            (args.output / kind / split).mkdir(parents=True, exist_ok=True)
        lines = obb_lines(mask)
        shutil.copy2(image, args.output / "images" / split / image.name)
        (args.output / "labels" / split / f"{image.stem}.txt").write_text("\n".join(lines), encoding="utf-8")
        counts[split][0] += 1
        counts[split][1] += len(lines)

    (args.output / "dataset.yaml").write_text(
        f"path: {args.output.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: barcode\n", encoding="utf-8")
    print(f"{len(sessions)} sessions, seed {args.seed}")
    for split, (n_images, n_boxes) in counts.items():
        print(f"{split}: {n_images} images, {n_boxes} boxes")


if __name__ == "__main__":
    main()
