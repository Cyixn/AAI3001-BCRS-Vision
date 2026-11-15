# Portland State can-shape pilot — 29 October 2026

This is a separate local research experiment for retained versus crushed can
shape. It does not measure a damage percentage, grade light versus severe dents,
assess hidden damage, or establish BCRS acceptance. The live scanner's bottle
checkpoint and runtime manifest were not replaced.

## Source audit

- Publisher: <https://web.cecs.pdx.edu/~singh/rcyc-web/dataset.html>
- Official download: <https://web.cecs.pdx.edu/~singh/rcyc-web/recycle_data_shuffled.tar.gz>
- Archive: 173,574,286 bytes; SHA-256
  `47152bedfa26b310df520944e6d843c6fc0ef8b26486593d96302e97c09142c2`.
- The archive contains one NPZ with `x_train`, `y_train`, `x_test`, `y_test`.
  Actual arrays: 9,200 training and 2,300 test images, RGB uint8, 128 × 128 HWC.
  This resolves conflicting split descriptions on the publisher pages for this
  downloaded version. The 32 × 32 archive was not used.
- Numeric label mapping was visually checked on eight training images per
  category. Label 2 is soda cans; label 3 is crushed soda cans. Other categories
  are excluded. The training contact sheet is local at
  `data/external/condition-public/psu/label-audit.png`.
- Source "soda can" includes retained shapes with some dents. Mapping it to
  the existing `intact` output means non-crushed shape, not damage-free.
- A clear dataset licence was not found on the inspected publisher pages. The
  paper's licence must not be assumed to cover its images. Redistribution of
  source data and experiment weights has not been cleared. Both remain ignored
  local artifacts; no external publication or commercial use is established.

## Split and duplicate checks

| Split | Retained shape | Crushed | Total |
|---|---:|---:|---:|
| Train | 1,472 | 1,472 | 2,944 |
| Validation | 368 | 368 | 736 |
| Original source test | 460 | 460 | 920 |

The preparer uses SHA-256 pixel hashes and 256-bit difference hashes with
Hamming distance <= 8. Exact duplicates: zero. Under this conservative
near-duplicate rule, all 4,600 images form separate groups. If linked groups
exist, training images linked to original test images are excluded, and groups
with conflicting labels are excluded. Validation takes 20% of development
groups per class using seed 3001. Test images remain in the original test split.

Physical-can IDs are unavailable. These checks do not establish independence
of physical cans, viewpoints, products, or backgrounds. The publisher warns
that backgrounds are highly similar. Random/grouped image-split performance
can overstate performance on new cans, backgrounds, and webcam crops.

## Training

MobileNetV3 Small features are transferred from the existing WaRP bottle
checkpoint and frozen. The classifier head is newly initialised and trained
on cached features. No extra pretrained weights are downloaded. Training uses
original images plus one fixed, seeded augmented view per training image:
quarter-turn rotation, affine rotation/translation/scale, and colour jitter.
Validation and test have no augmentation. Inputs use the existing aspect-ratio
preserving 192-pixel condition transform and deterministic sideways alignment.

CPU, three threads, seed 3001, 30 epochs, batch 128, AdamW learning rate 0.001,
weight decay 0.01, cross entropy with label smoothing 0.05. Validation balanced
accuracy selects the epoch, with validation loss as the tie-break. Epoch 29
was selected. Temperature selected on validation cross entropy was 1.0. The
abstention threshold remains fixed at 0.80. Training and final evaluation took
25.1 seconds on this machine, excluding data download/preparation.

## Recorded results

The test split was first inferred after epoch and temperature selection.

| True label | Predicted retained shape | Predicted crushed |
|---|---:|---:|
| Retained shape | 459 | 1 |
| Crushed | 4 | 456 |

Accuracy and balanced accuracy: **99.46%** (915/920). At score >= 0.80,
888 predictions are retained, 32 abstain as unclear, and all 888 retained
predictions are correct on this source test split. This is **not** webcam,
unseen-product, or BCRS performance. Scores are not physical damage percentages.

The saved model was separately loaded through condition inference. One original
test retained-shape example returned intact at 99.33%; one crushed example
returned crushed at 99.10%. These are integration examples, not another accuracy
measurement. No threshold or model changes followed test evaluation.

## Reproduction and trying the model

Run from the repository root after installing the project training dependencies.
Download the official archive into `data/external/condition-public/psu/`, then:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_psu_condition.py
.\.venv\Scripts\python.exe scripts/train_can_condition.py --evaluate-test
.\.venv\Scripts\python.exe scripts/predict_can_condition.py data/external/condition-public/psu/images/test-00005.png
```

Training refuses to overwrite an existing output directory. Use `--output` with
a new run directory when intentionally reproducing the experiment; pass its
checkpoint with `--weights` to the prediction script. Do not use repeated test
evaluations to tune a later model.

Local outputs:

- `data/external/condition-public/psu/manifest.json`: provenance, hashes, splits.
- `runs/condition/psu-can-mobilenet-v1/best.pt`: separate can checkpoint.
- `runs/condition/psu-can-mobilenet-v1/metrics.json`: validation, test, history.
- `runs/condition/psu-can-mobilenet-v1/split-manifest.json`: source image records.

The condition loader requires an explicit `metal_can` class for this checkpoint
and rejects it as a replacement for the default bottle model. Standalone testing
uses already cropped single-can images. The live scanner now auto-loads this
local can checkpoint alongside the bottle model if the file exists. Override
with `--can-condition-weights`; the file remains local and is not included in a
fresh clone. Health reports the available condition classes. Detected cans get
a **Crushed-shape confidence** meter based on `probabilities.crushed`; the
internal intact/crushed/unclear decision remains for checklist/verdict rules.
The result is experimental, not a damage percentage or an official acceptance
decision. A next useful assessment is a reviewed set from a different public
source and real camera views. No such evaluation has been completed.

The cloud integration supports this separate can model with `--onnx` and the
same CPU thread quota as the bottle model. Export and deployment staging accept
an explicit `--can-condition-weights` path; see [cloud deployment](../cloud-deployment.md).
The checkpoint is excluded from default cloud uploads. A code merge does not
enable it on an already running phone scanner; that requires including the
artifacts and redeploying after redistribution permission is confirmed.

Cloud compatibility checks on 2026-10-30: 110 JavaScript tests and 92 Python
tests passed. Both shape models were exported locally with ONNX opset 17.
Actual ONNX Runtime HTTP requests advertised both condition classes and routed
mixed can/bottle regions correctly. On the two integration examples above,
the largest absolute PyTorch/ONNX probability difference was below 0.000001
and the labels agreed. This checks implementation agreement, not new model
accuracy, phone camera performance, or a deployed Space.

## Frozen ImageNet comparison

The trainer now defaults to the recorded WaRP v1 backbone and uses validation
only unless `--evaluate-test` is passed. Use `--imagenet` for the same frozen
MobileNetV3 Small architecture with ImageNet features. Both runs used the
same manifest, seed, and head training recipe.

| Backbone | Clean validation argmax | Source test argmax | Source test coverage at 0.80 |
| --- | ---: | ---: | ---: |
| WaRP v1 | 732/736 | 915/920 | 888/920 |
| ImageNet | 736/736 | 918/920 | 895/920 |

The two fixed checkpoints both classified every accepted source-test example
correctly. In the scanner stress test on 120 PSU validation crops, ImageNet
caught 56/60 crushed cans with added crop padding (WaRP: 50/60) and gave one
false warning. With mild blur, WaRP called two crushed cans intact and
ImageNet abstained on its ten misses. Both models rejected 114/120 crops with
heavy blur and 120/120 resized to 80 px at the input quality checks. These
experiments used PSU crops throughout. The live default remains WaRP v1 transfer.

```powershell
.\.venv\Scripts\python.exe scripts/train_can_condition.py --imagenet --output runs/condition/psu-can-imagenet-frozen
.\.venv\Scripts\python.exe scripts/stress_can_condition.py runs/condition/psu-can-mobilenet-v1/best.pt runs/condition/psu-can-imagenet-frozen/best.pt
.\.venv\Scripts\python.exe -m bcrs_vision.detector_app --device cpu --can-condition-weights runs/condition/psu-can-imagenet-frozen/best.pt
```

When the existing damaged-can replay clips are available, pass their directory
with `--input` and a checkpoint with `--can-condition-weights` to
`scripts/evaluate_damaged_set.py`. Compare detector type and missed frames with
the forced can scores recorded for each crop. This replay samples frames and
does not reproduce browser routing or tracking.

### Camera augmentation and last-block fine-tuning

The camera recipe adds two reproducible variants per image with asymmetric
padding, mild Gaussian blur, and JPEG compression. Training also keeps the
original and prior affine/color view. Epoch selection uses clean validation
plus two separately seeded camera variants. The frozen run caches pooled
features. Fine-tuning starts from that checkpoint and caches the output of
the frozen layers before the final feature block. It updates the last block
and classifier for six epochs while keeping BatchNorm running statistics fixed.

```powershell
.\.venv\Scripts\python.exe scripts/train_can_condition.py --imagenet --camera-views --output runs/condition/psu-can-imagenet-camera
.\.venv\Scripts\python.exe scripts/train_can_condition.py --fine-tune-from runs/condition/psu-can-imagenet-camera/best.pt --camera-views --output runs/condition/psu-can-imagenet-camera-tail
.\.venv\Scripts\python.exe scripts/stress_can_condition.py runs/condition/psu-can-imagenet-frozen/best.pt runs/condition/psu-can-imagenet-camera/best.pt runs/condition/psu-can-imagenet-camera-tail/best.pt
```

Crushed cans flagged out of 60 per condition at the existing 0.80 threshold:

| Validation crop | Original ImageNet | Camera augmentation | Augmentation + fine-tuning |
| --- | ---: | ---: | ---: |
| Clean | 59 | 59 | 59 |
| Loose framing | 56 | 53 | 54 |
| Mild Gaussian blur | 50 | 53 | 54 |
| Horizontal motion blur | 45 | 49 | 50 |
| Sideways | 57 | 56 | 54 |

On motion blur, one crushed can was confidently called intact by the original
and augmented models. Fine-tuning increased that count to two. Keep the
augmented frozen checkpoint as the candidate for a camera trial. Both training
stages ran in about one minute each on CPU, and comparing the checkpoints
confirmed that fine-tuning changed only the last feature block and classifier.
These tests use existing PSU validation images and simulated camera effects.
The selected augmented checkpoint got 919/920 correct on the PSU source test
before abstention, up from 918/920 for the prior ImageNet checkpoint. At 0.80
it issued 896 decisions, all correct, and returned unclear for 24 examples.
