# Bottle-shape model on the full WaRP training set — 25 November 2026

Follow-up to [condition-public-2026-10-08](condition-public-2026-10-08.md) and
[condition-baseline-2026-11-14](condition-baseline-2026-11-14.md). The user asked
to retrain the bottle model on the whole public dataset instead of the capped download.

## What changed

- `scripts/fetch_condition_public.py` kept at most 250 training crops per WaRP
  category. It now takes `--cap` (default 250; `0` keeps all) and `--manifest`.
  The old `manifest.json` is untouched. The full set is in
  `data/external/condition-public/warp/manifest-full.json`. Licence check still
  passes (CC0).
- `scripts/train_condition_public.py` takes `--manifest`. Nothing else changed:
  same seed (3001), 12 epochs, augmentation, frozen early blocks, validation by
  capture group, temperature picked on validation, test scored once.

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe scripts/fetch_condition_public.py --cap 0 --manifest data/external/condition-public/warp/manifest-full.json
.\.venv\Scripts\python.exe scripts/train_condition_public.py --device cuda --manifest data/external/condition-public/warp/manifest-full.json --output runs/condition/warp-mobilenet-v3-full
.\.venv\Scripts\python.exe scripts/evaluate_condition_holdout.py evaluate --weights runs/condition/warp-mobilenet-v3-full/best.pt
```

| Split | v2 intact / crushed | v3-full intact / crushed |
|---|---:|---:|
| Train | 931 / 1,364 | 1,163 / 3,283 |
| Validation | 212 / 366 | 289 / 786 |
| WaRP test (same for both) | 256 / 684 | 256 / 684 |

Most of the added data is flattened (crushed) bottles, especially clear ones.
Best epoch 6, temperature 1.0.

## WaRP original test (940 crops)

| | v2 | v3-full |
|---|---:|---:|
| Balanced accuracy | 88.4% | 88.7% |
| Intact called intact | 238 / 256 | 226 / 256 |
| Crushed called crushed | 573 / 684 | 609 / 684 |
| Confident (score ≥ 0.80) | 698 | 798 |
| Accuracy when confident | 91.7% | 93.7% |

About the same overall. It catches more flattened bottles, calls more intact
bottles crushed, and is confident more often.

## Frozen team holdout (`condition-holdout-2026-11-14.jsonl`)

Shown label through `ConditionPreview` (guards and 0.80 threshold included):

| True | v2 intact / crushed / unclear | v3-full intact / crushed / unclear |
|---|---|---|
| Bottle intact (67) | 49 / 0 / 18 | 58 / **1** / 8 |
| Bottle light (7) | 6 / 0 / 1 | 6 / 0 / 1 |
| Bottle severe (2) | 1 / 0 / 1 | **2** / 0 / 0 |

| Crushed-score ranking, damaged vs intact bottles | v1 | v2 | v3-full |
|---|---:|---:|---:|
| AUROC | 0.39 | 0.38 | 0.60 |
| Intact crops scoring above the top damaged crop | 3 | 4 | 4 |

- **Damaged bottles caught: still 0 of 9.** 8 of 9 are now confidently called
  intact (v2: 7 of 9).
- Intact bottles are called intact more often (58 vs 49) and unclear less often,
  but one is now called crushed.
- The AUROC rise is from 9 crops of 5 physical bottles and is not reliable.

## Reading

More WaRP data does not fix the real problem. WaRP "crushed" means flattened on
a sorting belt; our damaged bottles are crinkled but keep their outline. More of
the same data teaches the same thing.

**Recommendation:** do not swap v3-full into the scanner. It is not clearly better
on team photos. Swapping would also require retraining the can head, because the
merged `shape-shared-v2` model needs both heads to share one frozen backbone
(`scripts/merge_condition_models.py` refuses otherwise).

Since the verdict change of the same day, shape no longer decides acceptance; it
only drives the card's damage meter and "needs a look" state. Eligibility depends
on whether the barcode and BCRS mark can be read. Effort on damaged containers is
better spent on the reader and mark detector, and on collecting more damaged team
bottles, than on this classifier.

Local outputs (not committed): `runs/condition/warp-mobilenet-v3-full/`,
`runs/condition-eval/warp-mobilenet-v3-full/`.
