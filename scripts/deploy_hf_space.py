"""Stage the scanner, its runtime models and the CPU Dockerfile, then upload them to a Hugging Face Space.

Only the files the hosted scanner needs are uploaded. Every model listed in
configs/runtime-models.json is checked against its recorded SHA-256 first.
Log in once with ``hf auth login`` (or set HF_TOKEN) before uploading.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs/runtime-models.json"
SPACE_FILES = ROOT / "deploy/huggingface"
CAN_MODEL_PATH = Path("runs/condition/psu-can-local-v2/best.pt")
# The scanner loads a merged bottle+can model from here when the file exists.
SHARED_SHAPE_PATH = Path("runs/condition/shape-shared-v2/best.pt")
PYTORCH_ROLES = {"box_type"}  # run in PyTorch on the Space, so they have no ONNX export


def verified_models(manifest: Path = MANIFEST, root: Path = ROOT) -> list[Path]:
    paths = []
    for model in json.loads(manifest.read_text(encoding="utf-8"))["models"]:
        path = root / model["path"]
        if not path.is_file():
            raise FileNotFoundError(f"Runtime model missing: {model['path']}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != model["sha256"]:
            raise ValueError(f"Runtime model does not match its recorded SHA-256: {model['path']}")
        paths.append(path)
    return paths


def onnx_exports(models: list[Path]) -> list[Path]:
    """The best.onnx exported beside each PyTorch checkpoint by scripts/export_onnx.py."""
    exports = [path.with_suffix(".onnx") for path in models if path.suffix == ".pt"]
    missing = [path for path in exports if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"ONNX export missing: {missing[0]}; run python scripts/export_onnx.py first")
    return exports


def stage(target: Path, root: Path = ROOT, onnx: bool = True,
          can_condition_weights: Path | None = None, shared_condition_weights: Path | None = None) -> list[str]:
    """Copy the Space contents into ``target`` and return their relative paths."""
    optional_models = []
    for weights, destination, flag in ((can_condition_weights, CAN_MODEL_PATH, "--can-condition-weights"),
                                       (shared_condition_weights, SHARED_SHAPE_PATH, "--shared-condition-weights")):
        if weights is None:
            continue
        if weights.suffix != ".pt" or not weights.is_file():
            raise ValueError(f"{flag} must name an existing .pt checkpoint")
        optional_models.append((weights, destination))
        if onnx:
            optional_models.append((onnx_exports([weights])[0], destination.with_suffix(".onnx")))
    shutil.copy2(SPACE_FILES / "Dockerfile", target / "Dockerfile")
    shutil.copy2(SPACE_FILES / "README.md", target / "README.md")
    shutil.copytree(root / "src/bcrs_vision", target / "src/bcrs_vision",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    manifest = root / "configs/runtime-models.json"
    models = verified_models(manifest=manifest, root=root)
    # The Space runs with --onnx; the .pt files stay for class names and shape-model metadata.
    roles = [m.get("role") for m in json.loads(manifest.read_text(encoding="utf-8"))["models"]]
    exported = [path for path, role in zip(models, roles) if role not in PYTORCH_ROLES]
    required = [manifest, *models, *(onnx_exports(exported) if onnx else [])]
    for path, relative in [(p, p.relative_to(root)) for p in required] + optional_models:
        (target / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target / relative)
    return sorted(p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("space_id", help="Space to create or update, for example your-username/bcrs-vision")
    parser.add_argument("--private", action="store_true", help="Create the Space as private (first upload only)")
    parser.add_argument("--dry-run", action="store_true", help="List the staged files without uploading")
    parser.add_argument("--can-condition-weights", type=Path,
                        help="Explicitly include a local can checkpoint and its ONNX export; check redistribution permission first")
    parser.add_argument("--shared-condition-weights", type=Path,
                        help="Include a merged bottle+can checkpoint (scripts/merge_condition_models.py) and its ONNX "
                        "export; it contains the can head, so check redistribution permission first")
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory() as staging:
        files = stage(Path(staging), can_condition_weights=args.can_condition_weights,
                      shared_condition_weights=args.shared_condition_weights)
        print(f"Staged {len(files)} files for {args.space_id}")
        if args.dry_run:
            print("\n".join(files))
            return
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(args.space_id, repo_type="space", space_sdk="docker",
                        private=args.private, exist_ok=True)
        api.upload_folder(folder_path=staging, repo_id=args.space_id, repo_type="space",
                          commit_message="Deploy BCRS Vision scanner", delete_patterns=["src/**"])
    print(f"Uploaded. Build progress: https://huggingface.co/spaces/{args.space_id}")


if __name__ == "__main__":
    main()
