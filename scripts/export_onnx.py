"""Export the runtime PyTorch models in configs/runtime-models.json to ONNX.

The two YOLO detectors are exported with dynamic input sizes because the
scanner runs them at several resolutions (640, 960, 1280 and rotated tiles).
The bottle shape classifier is exported at its fixed 192x192 input. Each
``best.onnx`` is written next to its ``best.pt``; ONNX files are gitignored,
so rerun this script after checkout instead of committing them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
MANIFEST = ROOT / "configs/runtime-models.json"
YOLO_ROLES = ("container", "container_bulk", "bcrs_mark")
SHAPE_ROLE = "bottle_shape_experimental"
OPSET = 17


def manifest_paths(manifest: Path = MANIFEST, root: Path = ROOT) -> dict[str, Path]:
    return {m["role"]: root / m["path"] for m in json.loads(manifest.read_text(encoding="utf-8"))["models"]}


def export_yolo(weights: Path) -> Path:
    from ultralytics import YOLO
    model = YOLO(str(weights))
    # Keep the training resolution as the exported default so calls that pass
    # no imgsz behave as they do with the .pt checkpoint.
    imgsz = model.overrides.get("imgsz", 640)
    return Path(model.export(format="onnx", dynamic=True, simplify=True, opset=OPSET, imgsz=imgsz))


def export_shape_classifier(weights: Path, container_class: str = "plastic_bottle") -> Path:
    import torch
    from bcrs_vision.condition_preview import INPUT_SIZE, ConditionPreview
    model = ConditionPreview(weights, container_class=container_class).model
    target = weights.with_suffix(".onnx")
    torch.onnx.export(model, torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE), str(target),
                      input_names=["images"], output_names=["logits"],
                      dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
                      opset_version=OPSET, dynamo=False)
    return target


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roles", nargs="+", default=[*YOLO_ROLES, SHAPE_ROLE],
                        choices=[*YOLO_ROLES, SHAPE_ROLE])
    parser.add_argument("--can-condition-weights", type=Path,
                        help="Also export this optional local PSU can checkpoint; it is not in the runtime manifest")
    args = parser.parse_args(argv)
    paths = manifest_paths()
    for role in args.roles:
        source = paths[role]
        target = export_yolo(source) if role in YOLO_ROLES else export_shape_classifier(source)
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        print(f"{role}: {target.relative_to(ROOT).as_posix()} "
              f"({source.stat().st_size / 1e6:.1f} MB -> {target.stat().st_size / 1e6:.1f} MB) sha256={digest}")
    if args.can_condition_weights:
        target = export_shape_classifier(args.can_condition_weights, container_class="metal_can")
        print(f"can_shape_experimental: {target} sha256={hashlib.sha256(target.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
