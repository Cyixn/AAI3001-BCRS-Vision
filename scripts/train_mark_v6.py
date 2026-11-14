"""Train the v6 BCRS mark detector (v4 data + small far-distance copies, half without a mark).

    python scripts/train_mark_v6.py --seeds 3001 3002 3003

Same settings as v4 (deposit-mark-v4-2026-11-14.md): initialised from v3, 1280 px,
batch 8, at most 30 epochs, patience 10. Runs go to runs/detect/deposit-mark-v6-1280-seed*.
"""
from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=[3001, 3002, 3003])
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    from ultralytics import YOLO

    for seed in args.seeds:
        YOLO(str(ROOT / "runs/detect/deposit-mark-oct1-v3-960/weights/best.pt")).train(
            data=str(ROOT / "data/processed/deposit-mark-v6/dataset.yaml"), epochs=30, patience=10,
            imgsz=1280, batch=8, seed=seed, deterministic=True, device=args.device, workers=4,
            project=str(ROOT / "runs/detect"), name=f"deposit-mark-v6-1280-seed{seed}")


if __name__ == "__main__":
    main()
