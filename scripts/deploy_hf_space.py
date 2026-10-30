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


def stage(target: Path, root: Path = ROOT, onnx: bool = True) -> list[str]:
    """Copy the Space contents into ``target`` and return their relative paths."""
    shutil.copy2(SPACE_FILES / "Dockerfile", target / "Dockerfile")
    shutil.copy2(SPACE_FILES / "README.md", target / "README.md")
    shutil.copytree(root / "src/bcrs_vision", target / "src/bcrs_vision",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    models = verified_models(root=root)
    # The Space runs with --onnx; the .pt files stay for class names and shape-model metadata.
    for path in [MANIFEST, *models, *(onnx_exports(models) if onnx else [])]:
        relative = path.relative_to(root)
        (target / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target / relative)
    return sorted(p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("space_id", help="Space to create or update, for example your-username/bcrs-vision")
    parser.add_argument("--private", action="store_true", help="Create the Space as private (first upload only)")
    parser.add_argument("--dry-run", action="store_true", help="List the staged files without uploading")
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory() as staging:
        files = stage(Path(staging))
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
