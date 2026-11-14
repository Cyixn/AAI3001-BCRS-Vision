"""Train the 3-class container detector (bottle, can, hand) with the mix25negreal-s recipe.

Same settings as runs/detect/mix25negreal-s-seed300x (yolo26s, 50 epochs, 640 px); only the
dataset changes. Saves candidates; it does not replace the deployed model.

  python scripts/train_hand_detector.py --seeds 3001 3002 3003
"""
import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data/processed/container-hand-v1/dataset.yaml"))
    parser.add_argument("--weights", type=Path, default=Path("weights/yolo26s.pt"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[3001, 3002, 3003])
    parser.add_argument("--name", default="hand-v1-s", help="run name prefix")
    args = parser.parse_args()
    from ultralytics import YOLO
    for seed in args.seeds:
        YOLO(str(args.weights.resolve())).train(
            data=str(args.data.resolve()), epochs=50, patience=15, batch=8, imgsz=640, device="0",
            workers=2, seed=seed, deterministic=True,
            project=str(Path("runs/detect").resolve()), name=f"{args.name}-seed{seed}")


if __name__ == "__main__":
    main()
