# Container condition baseline on team photos — 14 November 2026

Question: can the current shape model tell a damaged bottle or can (not eligible
for return) from an intact one on our own photos? Short answer: **no**. On team
phone photos it found none of the 9 damaged bottle crops, and its crushed score
ranks damaged bottles *below* intact ones. Cans are never assessed on this machine.

## What runs today

- Bottles: `ConditionPreview` (`src/bcrs_vision/condition_preview.py`), a
  MobileNetV3-Small trained only on WaRP-C recycling-plant crops, where
  "crushed" means **flattened**. Inputs that are too small or blurred abstain.
  Otherwise the top class is shown when its score is at least 0.80, and the
  result is "unclear" below that.
- Two bottle checkpoints are in use. The local `scanner-mark-v4` launch config passes
  `runs/condition/warp-mobilenet-v1/best.pt`. `configs/runtime-models.json`
  (cloud/default) points at `warp-mobilenet-v2/best.pt`. Both are scored below.
- Cans: `detector_app` auto-loads `runs/condition/psu-can-mobilenet-v1/best.pt`
  only if the file exists. It does not exist here, so every can returns "No condition
  model loaded" (shown as unclear).

## Frozen holdout

`data/annotations/condition-holdout-2026-11-14.jsonl` was built by
`scripts/evaluate_condition_holdout.py freeze` before any retraining. It
refuses to overwrite itself. It contains every human-checked team object that
carries a `deformation` attribute, from `container-drive-v1`,
`drive-2026-10-26-queue` (status `checked`), `c04-next-draft` and
`logo-closeups-queue`. It is de-duplicated by file SHA-256, with zero duplicate
images. Each row stores the path, SHA-256, human box, class, deformation level
and container group.

| Class | Deformation | Objects | Containers |
|---|---|---:|---:|
| plastic_bottle | intact | 67 | 36 |
| plastic_bottle | light | 7 | 4 |
| plastic_bottle | severe | 2 | 2 |
| metal_can | intact | 34 | 17 |
| metal_can | light/severe | **0** | **0** |

Caveats:
- Only 5 physical damaged bottles exist (C02-002, C02-003, C02-004, C03-001,
  C03-005), all from two collectors.
- C03-001 is labelled `light` in three photos and `severe` in one.
- Queue groups (`C03:C03-no-capture-time`) are not physical-container IDs. Several
  crinkled clear water bottles in that group are labelled `intact`. They look
  similar to C03-001/C03-005 and may be the same bottles, so they need a label
  re-check.
- Boxes are human boxes on 12 MP phone photos (EXIF-upright), not detector
  boxes on webcam frames.

## Results

`python scripts/evaluate_condition_holdout.py evaluate --weights <ckpt>` runs on CPU
through `ConditionPreview.predict`, so the size/blur guards, sideways rotation and
0.80 threshold are included. Outputs, including `team-bottles.jpg` contact
sheets, go to `runs/condition-eval/<ckpt>/`.

**Harness check (WaRP original test, 940 crops, v1):** argmax rows
intact 238 / crushed 17 / guard 1 and crushed→intact 142 / crushed 530 /
guard 12. 673 were accepted at 0.80, with 89.9% accepted accuracy. The
documented values are 237/19, 134/550, 707 accepted and 89.67%. The small
differences come from the app guards and sideways rotation that the original
evaluation did not apply. The harness matches training preprocessing.

**Team holdout (decision = shown label):**

| True | v1 intact | v1 crushed | v1 unclear | v2 intact | v2 crushed | v2 unclear |
|---|---:|---:|---:|---:|---:|---:|
| bottle intact (67) | 60 | 0 | 7 | 49 | 0 | 18 |
| bottle light (7) | **6** | 0 | 1 | **6** | 0 | 1 |
| bottle severe (2) | **1** | 0 | 1 | **1** | 0 | 1 |
| can intact (34) | – | – | 34 (no model) | – | – | 34 (no model) |

- **Damaged bottles caught: 0/9 for both checkpoints.** 7/9 were confidently passed
  as intact, with crushed scores of 0.01–0.10. The costly error is a damaged
  bottle accepted as returnable, and that is exactly what happens.
- No threshold fixes this. The ranking AUROC of crushed score for damaged vs. intact
  bottles is **0.40 (v1)** and **0.38 (v2)**, worse than chance. The
  highest-scoring damaged crop (0.32 for v1) is beaten by 3 of the 67 intact crops.
- Intact bottles are never called crushed. v2 abstains more (18 vs 7 unclear).
- Cans: 0 coverage.

Why: the damage in our photos is squeezed or crinkled empty clear bottles that
keep a bottle silhouette. WaRP "crushed" is flattened plant-belt waste, so the
model learned the silhouette, not the surface damage. This sample is far too
small for confidence intervals to mean much: with 9 crops from 5 bottles,
0/9 is consistent with a true recall anywhere from 0 to about 30%. The
direction is still unambiguous.

## Eligibility rule agreed after this baseline

A damaged container is **not eligible** when damage obstructs **either** the
BCRS deposit logo **or** the barcode; a dent that leaves both readable is still
eligible. Under that rule, the shape-only score above is the wrong target. For
example, C02-004 is dented, but its logo is visible and its barcode is clear.
Next labels, per physical container: `damage` (none/light/severe),
`mark_obstructed_by_damage` and `barcode_obstructed_by_damage`
(yes/no/not visible in this view), with `eligible` derived from them. These
will be added to this holdout and to a curated phone and webcam damaged set
the user is preparing, before any retraining.

## What this baseline does not cover

Webcam frames (the reviewed `multi-item`/`single-item` sets carry no condition
labels), detector-box crops, damaged cans, and the PSU can model (not present
locally). Any later model must be reported on this same frozen file, with
selection done on separate data.
