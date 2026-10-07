"""Train a candidate with rotation/scale augmentation and reviewed negatives.

This script saves a candidate; it does not replace the deployed model.
"""
from pathlib import Path
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed/container-robustness-reviewed-v4/dataset.yaml"))
    parser.add_argument("--weights", type=Path, default=Path("runs/detect/pilot50-yolo26n-seed3001/weights/best.pt"))
    parser.add_argument("--name", default="container-robustness-reviewed-v4-seed3001")
    args = parser.parse_args()
    from ultralytics import YOLO
    YOLO(str(args.weights)).train(
        data=str(args.data), epochs=30, patience=10, batch=4, imgsz=640,
        device="cpu", workers=0, seed=3001, degrees=180, scale=.8,
        translate=.2, mosaic=1., close_mosaic=5, fliplr=.5, flipud=.2,
        multi_scale=.25, optimizer="AdamW", lr0=.0005,
        project=str(Path("runs/detect").resolve()), name=args.name,
        plots=False, verbose=False,
    )


if __name__ == "__main__":
    main()
