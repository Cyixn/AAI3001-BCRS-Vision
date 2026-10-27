# Grounding DINO labels for the YOLO container detector

Date: 2026-10-27. Spec: `docs/superpowers/specs/2026-10-27-grounding-dino-yolo-labels-design.md`.

## Result

**Fail under the pre-set rule.** Grounding DINO data more than doubled can hits on the test
split (median 7 → 15 of 18) but cost 3 bottle hits (median 16 → 13 of 17). The rule allowed
at most 1. The scanner's default weights are unchanged.

## Data

| Source | Train images | Notes |
|---|---|---|
| `container-drive-v1` train | 105 | unchanged; val 16 and test 35 identical in both variants |
| Drive queue boxes checked after v1 | 38 | of 49; 11 dropped because their group is a v1 val/test container or matches a test barcode (`bc-8888196906335`) |
| Can copies (base only) | 3 | to reach 1/3 can boxes; gdino needed none, so train data differs by these 3 copies as well as the Grounding DINO images |
| Kaggle Drinking Waste (CC0), gdino only | 800 | 400 per class, sampled from 2,303 photos with one box whose type agreed with the folder; dropped: 63 several boxes, 201 type disagreed, 1 no box |
| Logo close-up crops, gdino only | 111 | user confirmed 139 of 256 (80 can, 59 bottle) and skipped 117; 28 dropped because another container sat in the crop |

Train boxes: base 49 can / 97 bottle; gdino 521 can / 533 bottle. Grounding DINO was
`IDEA-Research/grounding-dino-base`, prompt `"aluminium can. plastic bottle."`, thresholds
0.35/0.25. Its boxes were tight; its type guesses on the logo photos were often wrong, which
the user's review corrected.

## Comparison (test split, 35 photos)

Scanner-style hits: correct class and IoU ≥ 0.5 at the scanner threshold.
Training recipe for every run: from pilot50, 50 epochs (patience 15), 640 px, batch 8.

| Run | Bottle /17 | Can /18 | Extra boxes | mAP50 bottle / can |
|---|---|---|---|---|
| pilot50 (deployed) | 16 | 1 | 18 | 0.780 / 0.570 |
| container-drive-v1-seed3001 | 16 | 8 | 17 | 0.917 / 0.848 |
| base seed 3001 | 16 | 6 | 15 | 0.876 / 0.813 |
| base seed 3002 | 12 | 17 | 13 | 0.914 / 0.727 |
| base seed 3003 | 17 | 7 | 13 | 0.977 / 0.987 |
| gdino seed 3001 | 13 | 17 | 8 | 0.954 / 0.906 |
| gdino seed 3002 | 12 | 15 | 16 | 0.887 / 0.772 |
| gdino seed 3003 | 17 | 8 | 14 | 0.908 / 0.939 |
| **median base** | **16** | **7** | | |
| **median gdino** | **13** | **15** | | |

Raw output: `runs/detect/gdino-comparison.json`.

## Reading

- Seeds disagree a lot in both variants (base cans 6–17, gdino cans 8–17). With 35 test
  photos and 6 can products, the split cannot separate small effects; the medians are a
  rough guide only.
- Median bottle mAP50, which looks across all thresholds, is about the same (gdino 0.908,
  base 0.914). The bottle loss shows up in hits at the scanner's single threshold. This run
  did not record *why* those bottles were missed (wrong class, low score or poor box), so
  a confusion breakdown is the next check.
- Every trained model is far better on cans than the deployed pilot50 (1 of 18).

## Caveats

- All 35 test JPEGs have EXIF orientation 1, so the scanner-style scoring (which reads raw
  pixels) and the labels share one frame.
- Of the 28 dropped logo photos, 103 of 105 blocking boxes lay outside the confirmed box
  (other containers); 2 sat inside it (a Grounding DINO box on part of the held container).

- pilot50 used 10 of today's test photos to choose its checkpoint. Both variants start
  from it, so they share this advantage.
- Kaggle products may overlap test products. Exact duplicates were blocked by SHA-256;
  look-alikes were not.
- Test photos are phone photos, not webcam frames, so live behaviour is untested.
- gdino seed 3003 was interrupted at epoch 18 and retrained from scratch; the partial run
  is kept as `drive-v2-gdino-seed3003-interrupted` and was not scored.
