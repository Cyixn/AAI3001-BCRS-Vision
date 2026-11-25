# Detector baseline training

> **History.** This is a dated planning record, kept as written. For the final system see [System architecture](architecture.md) and the [documentation index](README.md).

The first detector baseline uses the reconciled 50-image pilot dataset and a
group-safe split. Images of the same physical container and capture session are
kept in one split.

## Frozen pilot dataset

- Manifest: `data/annotations/pilot50-reconciled-reviewed.jsonl`
- Split: `data/splits/pilot50-v1-seed3001.jsonl`
- Split seed: `3001`
- Split size: 30 train, 10 validation, 10 test images
- Split SHA-256: `68EBEFC1B74251BE51EF7A3AD7BA3EFD8E788BC5D07AFA31C16A435123062CC9`
- Exported dataset: `data/processed/pilot50-v1/dataset.yaml`

These generated data files are intentionally excluded from Git. Keep the split
file with the team dataset so everyone evaluates the same held-out images.

## Environment

Create an environment and install the project plus the optional training tools.
Install the appropriate CUDA-enabled PyTorch build first on an NVIDIA machine;
otherwise the default PyTorch package may be CPU-only.

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
python -m pip install -e ".[train]"
```

Confirm that `torch.cuda.is_available()` is `True` before a GPU run.

## Reproduce the baseline

```powershell
$env:YOLO_CONFIG_DIR = (Resolve-Path ".yolo-config").Path
bcrs-train --data data/processed/pilot50-v1/dataset.yaml
```

Defaults are YOLO26n pretrained weights, 640-pixel input, batch size 8, 50
epochs, early-stopping patience 20, and seed 3001. Training selects the best
checkpoint using the validation set and evaluates that checkpoint once on the
held-out test set. Outputs, plots, weights, and `run_summary.json` are written
under `runs/detect/` and excluded from Git.

This run is a pipeline baseline for the small starter set. Add later samples to
a new manifest and split version rather than changing `pilot50-v1`.

The completed first run is recorded in
[Pilot50 YOLO26n detector baseline](experiments/pilot50-yolo26n-baseline.md).
