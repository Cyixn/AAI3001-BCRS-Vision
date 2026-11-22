"""Merge the bottle and can shape checkpoints into one shared-backbone model.

The can checkpoint was trained on the bottle checkpoint's frozen features, so
both share an identical MobileNetV3 backbone and differ only in their
classifier heads. The merged file holds that backbone once plus both heads,
each with its own temperature and threshold, so scores match the separate
models exactly. The merge refuses checkpoints whose backbones differ.

The can head comes from the PSU recycling dataset, whose redistribution
permission is unconfirmed; the merged file inherits that restriction.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DEFAULT_CAN = ROOT / "runs/condition/psu-can-local-v2/best.pt"
DEFAULT_OUTPUT = ROOT / "runs/condition/shape-shared-v2/best.pt"


def merge(bottle: Path, can: Path) -> dict:
    import torch
    from bcrs_vision.condition_preview import CLASSES
    checkpoints = {"plastic_bottle": torch.load(bottle, map_location="cpu", weights_only=True),
                   "metal_can": torch.load(can, map_location="cpu", weights_only=True)}
    for category, checkpoint in checkpoints.items():
        if checkpoint.get("classes") != list(CLASSES) or "heads" in checkpoint:
            raise ValueError(f"{category}: expected a single-type intact/crushed checkpoint")
        if checkpoint.get("container_class", "plastic_bottle") != category:
            raise ValueError(f"{category}: checkpoint is for {checkpoint.get('container_class', 'plastic_bottle')}")
    bottle_state, can_state = (checkpoints[c]["state_dict"] for c in ("plastic_bottle", "metal_can"))
    backbone = [key for key in bottle_state if not key.startswith("classifier.")]
    if set(backbone) != {key for key in can_state if not key.startswith("classifier.")} or \
            not all(torch.equal(bottle_state[key], can_state[key]) for key in backbone):
        raise ValueError("Backbones differ: the can head was not trained on this bottle checkpoint")
    state = {key: bottle_state[key] for key in backbone}
    heads = []
    for index, (category, path) in enumerate((("plastic_bottle", bottle), ("metal_can", can))):
        checkpoint = checkpoints[category]
        for key, value in checkpoint["state_dict"].items():
            if key.startswith("classifier."):
                state[f"heads.{index}.{key.removeprefix('classifier.')}"] = value
        heads.append({"container_class": category, "threshold": float(checkpoint.get("threshold", .8)),
                      "temperature": float(checkpoint.get("temperature", 1)),
                      "public_only": checkpoint["public_only"], "source_checkpoint": path.parent.name,
                      "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    return {"state_dict": state, "classes": list(CLASSES), "heads": heads,
            "public_only": all(head["public_only"] for head in heads)}


def main(argv: list[str] | None = None) -> None:
    import torch
    from bcrs_vision.detector_app import manifest_weights
    from export_onnx import export_shape_classifier
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bottle", type=Path, help="Default: bottle_shape_experimental in configs/runtime-models.json")
    parser.add_argument("--can", type=Path, default=DEFAULT_CAN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite {args.output}")
    merged = merge(args.bottle or manifest_weights("bottle_shape_experimental"), args.can)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(merged, args.output)
    onnx = export_shape_classifier(args.output)
    print(f"Merged {', '.join(h['source_checkpoint'] for h in merged['heads'])} -> {args.output} and {onnx}")


if __name__ == "__main__":
    main()
