# Public-only bottle condition pilot — 8 October 2026

This is a trained two-class plastic-bottle **shape** experiment. It is not a
damage-percentage estimator, can-damage model, or refund decision.

## Data and meaning of the labels

Only [WaRP-C](https://github.com/AIRI-Institute/WaRP) bottle crops were used.
GitHub source is pinned to `4f5f8cf6d3154d9ae0cde0c7c6333d307a12740b`.
The publisher's [Kaggle listing](https://www.kaggle.com/datasets/parohod/warp-waste-recycling-plant-dataset)
declares **CC0: Public Domain**; the fetcher checks and stores that publisher
metadata rather than inferring a license from public visibility.

Original paired categories: blue, blue5l, dark, green, milk, oil and transp.
WaRP states that `-full` means **air-filled / not flat**. Those crops map to
`intact`; the matching categories without that suffix map to `crushed`.
Thus “Intact shape” means retained overall shape, not proof of no dent, cut,
scratch or structural damage. Ambiguous examples, occlusion and imperfect
source labels remain possible. Glass, cans, detergents and unpaired categories
are excluded. The stock-photo Jarvis dataset was inspected but **not used**.
No project/team images or the user's camera screenshots entered training,
validation or model selection. The backbone is publicly available ImageNet
pretraining from torchvision, not a private condition dataset.

Download selection uses seed 3001 and a cap of 250 original training crops
per source category, preserving all original test crops. Acquired 3,836 images.
Twenty-three exact matches to the test pool are removed from the training
pool. Validation is 20% of source capture groups from the remaining training
pool: all crops from a single source frame stay together. Exact SHA-256 and
capture-group overlap are zero between all three splits. This is not a claim
of physical-bottle independence; the source does not identify every object.

| Split | Retained shape | Flattened | Total |
|---|---:|---:|---:|
| Training | 931 | 1,364 | 2,295 |
| Validation | 212 | 366 | 578 |
| Original held-out test | 256 | 684 | 940 |

Local provenance: `data/external/condition-public/warp/manifest.json` records
every original path, URL, SHA-256, category, label and capture group.
Manifest SHA-256: `91d97435836e28fc2553c74c9e3218c328c9fea0861b8df081b775ff636f3fc9`.

## Training

- torchvision MobileNetV3 Small, ImageNet pretrained; final linear layer
  replaced by two outputs, ordered `intact`, `crushed`.
- Input 192 × 192 RGB, aspect-ratio-preserving gray letterbox and ImageNet
  normalization. Early feature blocks `features[:9]` frozen, remaining blocks
  and head fine-tuned. Frozen blocks stay in evaluation mode during training.
- 12 epochs, batch 32, seed 3001, class-balanced weighted sampling.
- AdamW, learning rate 0.0005, weight decay 0.01; cross entropy with label
  smoothing 0.05. Apple MPS training; measured training/evaluation 62.9 seconds.
- Training-only augmentation: quarter-turn rotations, horizontal/vertical
  flips, affine ±25°, translation ±6%, scale 0.75–1.0, and brightness/contrast/
  saturation/hue jitter. No validation or test augmentation.
- Epoch 11 selected by validation balanced accuracy. Temperature 1.25 selected
  from a fixed grid on validation cross entropy. Test evaluated once afterward.
- PyTorch 2.14.0, torchvision 0.29.0 in the current local runtime.

## Held-out results

Test accuracy **83.72%**, balanced accuracy **86.49%**. This same-plant public
test does not establish webcam or unseen-product accuracy.

| True label | Predicted retained shape | Predicted flattened |
|---|---:|---:|
| Retained shape | 237 | 19 |
| Flattened | 134 | 550 |

At the fixed 0.80 model-score threshold, 707/940 predictions are accepted and
233/940 abstain. Accuracy among accepted predictions is **89.67%**. These
numbers evaluate the classifier on original public crops, before the app's
additional minimum-size/blur guards. Neither the score nor those measurements
represent a percentage of physical damage. False intact predictions remain a
material limitation, so this result does not change scan readiness or eligibility.

Checkpoint and full metrics: `runs/condition/warp-mobilenet-v1/best.pt` and
`metrics.json`; split manifest in the same directory. The selected `best.pt`
checkpoint is included in Git with a checksum in `configs/runtime-models.json`.
Metrics, split artifacts and source images remain local; source images are not
redistributed with the model.

## Integration and validation

`POST /api/condition` receives an image plus up to ten normalized container
regions and class labels. It classifies only plastic bottles. Minimum crop
dimensions: short side 48 pixels, long side 96 pixels. Faint or blurred crops
abstain; no full-scene classification is silently performed when a detector
misses the bottle. An explicit cropped-photo test bypasses container detection
for damaged bottles the detector does not recognize.

Measured real HTTP predictions: a held-out flattened bottle returned crushed
at 87.9%, a held-out retained-shape bottle returned intact at 97.2%, and another
flattened example abstained at 77.0%. Those are selected integration examples,
not another accuracy test. A pre-existing upright user-bottle fixture, used
only after training for integration, returned intact at 92.1% on its detected
crop. It was not used for training or tuning. CPU classifier inference measured
6.8–8.3 ms on the selected public crops and 55.6 ms on that larger fixture.
Concurrent HTTP replay completed **11.4 container responses/second** across
30 frames while mark and condition requests ran in the background; all
requests succeeded. This is a replay measurement, not a fresh webcam FPS test.

Regression checks cover unsupported/small/blank crops, invalid coordinates,
uncertain scores, independent HTTP routing, asynchronous request limits,
discarding late results after stop/reset, spatial mismatch and cache expiry,
and report separation from damage verification. Browser photo controls were
tested with held-out public crops. The user's damaged bottle has **not** been
tested yet; its camera result is the next real-world check.

Citation: Yudin et al., *Hierarchical waste detection with weakly supervised
segmentation in images from recycling plants*, Engineering Applications of
Artificial Intelligence 128 (2024), 107542.
