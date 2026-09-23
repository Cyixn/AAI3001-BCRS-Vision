# Pilot50 YOLO26n detector baseline

## Identity

- Experiment ID: `pilot50-yolo26n-seed3001`
- Date: 2026-09-23
- Objective: prove the reviewed annotation, leakage-safe split, training, and
  held-out evaluation path end to end

## Reproducibility

- Dataset version: `pilot50-v1`
- Manifest: `data/annotations/pilot50-reconciled-reviewed.jsonl`
- Split: `data/splits/pilot50-v1-seed3001.jsonl`
- Split seed: `3001`
- Split SHA-256: `68EBEFC1B74251BE51EF7A3AD7BA3EFD8E788BC5D07AFA31C16A435123062CC9`
- Model: YOLO26n pretrained checkpoint
- Random seed: `3001`, deterministic mode enabled
- Software: Python 3.12.14, Ultralytics 8.4.160, PyTorch 2.14.0+cu130
- Hardware: NVIDIA GeForce RTX 5060 Laptop GPU, 8 GB VRAM

## Training

- Images: 30 train, 10 validation, 10 held-out test
- Input resolution: 640 pixels
- Batch size: 8
- Epochs: 50; early-stopping patience 20
- Optimiser selected by Ultralytics: AdamW
- Training duration: approximately 0.022 hours
- Best checkpoint size: 5,374,853 bytes
- Best checkpoint SHA-256:
  `1B976034FEC47FC919C0150FDE6419394D413CA7A342ECFF4BD1C77967B27E1D`

## Held-out test results

| Scope | Precision | Recall | mAP@50 | mAP@50-95 |
| --- | ---: | ---: | ---: | ---: |
| Overall | 0.554 | 0.802 | 0.592 | 0.263 |
| Plastic bottle | 0.327 | 1.000 | 0.578 | 0.249 |
| Metal can | 0.781 | 0.605 | 0.606 | 0.276 |

GPU timing per image at batch size 8 was 2.0 ms preprocessing, 20.8 ms
inference, and 1.2 ms postprocessing. The checkpoint and generated plots are
stored locally under `runs/detect/pilot50-yolo26n-seed3001/` and are excluded
from Git.

## Interpretation and next experiment

This run validates the pipeline, not a production-quality accuracy claim. Each
test class has only four to six objects, so one miss changes the reported
metrics substantially. The next detector experiment should use the larger team
dataset, retain group-safe splitting, and compare against this frozen baseline.
