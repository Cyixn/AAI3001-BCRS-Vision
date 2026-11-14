# BCRS mark detector v4 (2026-11-14)

Follows `deposit-mark-baseline-2026-11-14.md`. It uses the same 20-photo holdout and the same script, so the figures can be compared directly.

## Labels

`scripts/draft_mark_closeups.py` queued the 196 Drive close-ups (`BCRS_Logo_Collation (Close-Up)`) not covered by any earlier mark review. Photos are grouped by physical container: shots at most 8 s apart, joined by a shared barcode. No group touches the holdout.

Draft boxes came from v3 (scanner setup, confidence ≥ 0.5). Every photo was then confirmed by hand in `bcrs_vision.mark_workbench`. Confirmed labels are in `data/annotations/deposit-mark-closeups-2026-11-14-review.jsonl`: 167 photos with a mark (170 boxes) and 29 without.
- v3 had drafted a box on only 111 of the 167 photos with a mark.
- A random check of 40 confirmed boxes found all of them correct and tight.

## Dataset

`scripts/build_mark_dataset_v4.py` merges all four human-reviewed mark files (October, C04, Drive, 2026-11-14 close-ups) into `data/processed/deposit-mark-v4/` (gitignored).
- Photos are grouped across files by review group, capture time (≤ 8 s) and barcode.
- The groups holding the 20 holdout photos are dropped.
- About 15% of the remaining groups go to validation (seed 3001).

| Split | Photos | With mark | Boxes | Groups |
|---|---:|---:|---:|---:|
| Train | 209 | 180 | 186 | 117 |
| Validation | 46 | 33 | 33 | 21 |

v3 trained on 86 photos (49 with a mark). The older provisional pilot boxes (starter, C01) are not in v4. Their effect carries over only through the v3 starting weights.

## Training

Each model was initialised from v3 (`deposit-mark-oct1-v3-960`). v3's settings were kept (batch 8, default augmentation, patience 10, 30 epochs at most) except the input size, now 1280 px to match the scanner. Seeds 3001–3003 are in `runs/detect/deposit-mark-v4-1280-seed*` (gitignored).

| Seed | Best epoch | Val precision | Val recall | Val mAP50 | Val mAP50-95 |
|---|---:|---:|---:|---:|---:|
| 3001 | 22 | 0.965 | 0.939 | 0.989 | 0.775 |
| 3002 | 17 | 0.916 | 0.999 | 0.980 | 0.767 |
| 3003 | 9 | 0.941 | 1.000 | 0.988 | 0.771 |

Validation photos are close-ups very like the training photos, so these figures are optimistic. Use them only to pick an epoch.

## Holdout (scanner setup, pass = confidence ≥ 0.75)

| Model | Marks passed: native / 2000 / 1000 / 640 px | Lowest true-mark score | No-mark photos passed: native / 2000 / 1000 / 640 |
|---|---|---|---|
| v3 (deployed) | 11 / 11 / 11 / 9 of 12 | 0 (one missed at every size) | 2 / 1 / 1 / 0 of 8 |
| v4 seed 3001 | 12 / 12 / 12 / 12 | 0.76 | 1 / 1 / 0 / 0 |
| v4 seed 3002 | 12 / 12 / 12 / 12 | 0.83 | 1 / 1 / 1 / 0 |
| v4 seed 3003 | 12 / 12 / 12 / 12 | 0.78 | 1 / 1 / 1 / 0 |

Median mark width at each size: 532, 266, 133 and 85 px. The plain 960 px setup (no retries) passes 11–12 of 12 for every v4 seed; v3 passed 8.

**What changed:**
- v4 passes the mark v3 always missed (`IMG_4607`, black on white) and the gold Stella Artois mark, which v3 found only with the retries.
- At 85 px, v3 dropped 3 marks below 0.75; v4 drops none.
- The round "9" (Buzzer) and the "Sodium Free" badge no longer pass. New false passes:
  - a round flower emblem on Chang Espresso Lager (`181651`, seed 3001, 0.81);
  - a blurred bottle cap on a shelf in the 1664 Blanc photo (`182008`, seeds 3002/3003, 0.77–0.88).

  Round shapes still cause most false marks, and only 46 of the 255 training photos have no mark.

**Choice:** seed 3001 has the best validation mAP50-95. On the holdout it also has the fewest false passes at live-crop sizes (0 of 8 at 1000 and 640 px). It was picked on validation, before looking at the holdout.

## Limits

- Twelve marks and eight no-mark photos: one photo moves recall by about 8 points and the false-pass rate by about 12. Gaining one mark and losing one false pass is a real direction but not a measured rate.
- Shrinking photos only approximates distance; live blur, glare and motion are not tested.
- The draft boxes came from v3, which may have biased the new labels toward what v3 already saw. The 56 photos v3 did not draft were labelled from scratch.
- Not deployed. `configs/runtime-models.json` still points `bcrs_mark` at v3. Before switching, run a live scanner session with seed 3001 and save item crops where the mark is missed or a different logo passes.

## Next

- Hard negatives: round emblems, badges, numerals, caps, warning pictograms, ideally from the products above (except the holdout products themselves).
- A live-crop test set saved from the scanner, to replace the shrunken-photo proxy.
