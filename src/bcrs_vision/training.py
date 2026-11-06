"""Reproducible Ultralytics detector training for frozen BCRS datasets."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TrainingConfig:
    data: Path
    model: str = "yolo26n.pt"
    epochs: int = 50
    imgsz: int = 640
    batch: int = 8
    device: str = "0"
    workers: int = 4
    cache: str = ""
    seed: int = 3001
    patience: int = 20
    project: Path = Path("runs/detect")
    name: str = "pilot50-yolo26n-seed3001"


def _json_value(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def train_detector(config: TrainingConfig) -> Path:
    """Train on train/val, evaluate best weights once on test, and save a summary."""
    data = config.data.resolve()
    project = config.project.resolve()
    if not data.is_file():
        raise FileNotFoundError(f"Dataset configuration not found: {data}")

    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover - depends on optional package
        raise RuntimeError(
            'Training dependencies are missing. Install with: pip install -e ".[train]"'
        ) from exc

    model = YOLO(config.model)
    train_result = model.train(
        data=str(data),
        epochs=config.epochs,
        imgsz=config.imgsz,
        batch=config.batch,
        device=config.device,
        workers=config.workers,
        cache=config.cache or False,
        seed=config.seed,
        deterministic=True,
        patience=config.patience,
        project=str(project),
        name=config.name,
        exist_ok=False,
        pretrained=True,
        plots=True,
        val=True,
    )

    train_dir = Path(train_result.save_dir).resolve()
    best_weights = train_dir / "weights" / "best.pt"
    test_result = YOLO(str(best_weights)).val(
        data=str(data),
        split="test",
        imgsz=config.imgsz,
        batch=config.batch,
        device=config.device,
        workers=config.workers,
        project=str(project),
        name=f"{config.name}-test",
        exist_ok=False,
        plots=True,
    )

    summary = {
        "config": {key: _json_value(value) for key, value in asdict(config).items()},
        "best_weights": str(best_weights),
        "test_metrics": {
            key: _json_value(value) for key, value in test_result.results_dict.items()
        },
        "test_speed_ms_per_image": {
            key: _json_value(value) for key, value in test_result.speed.items()
        },
    }
    summary_path = train_dir / "run_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", default="yolo26n.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=4)
    # "ram" keeps resized training images in memory instead of decoding them every epoch.
    parser.add_argument("--cache", choices=["", "ram", "disk"], default="")
    parser.add_argument("--seed", type=int, default=3001)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--project", type=Path, default=Path("runs/detect"))
    parser.add_argument("--name", default="pilot50-yolo26n-seed3001")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary = train_detector(TrainingConfig(**vars(args)))
    print(f"Training and held-out evaluation complete: {summary}")


if __name__ == "__main__":
    main()
