# BCRS mark detector baseline (2026-11-14)

A fixed reference for later mark-detector changes. The model is the deployed `bcrs_mark` model, `runs/detect/deposit-mark-oct1-v3-960/weights/best.pt` (sha256 `8ed0749c…`).

## Holdout

`data/annotations/deposit-mark-holdout-2026-11-14.jsonl` lists 20 photos (12 with a mark, 8 without) from product groups that no mark checkpoint trained on:

| Source review file | Groups | Photos (with mark / without) |
|---|---|---|
| `deposit-mark-oct1-first-pass.jsonl` | 5 reserved beers (`holdout_candidate`) | 10 (5 / 5) |
| `deposit-mark-c04-review.jsonl` | C04-001, C04-005 (C04 test split) | 6 (4 / 2) |
| `deposit-mark-drive-review.jsonl` | DM-001 (close-ups test split) | 4 (3 / 1) |

The images come from `data/interim/drive-2026-10-26/` and are checked against the reviewed SHA-256. Boxes refer to the upright (EXIF-rotated) photo. Any future training set must exclude these groups.

## Method

`scripts/evaluate_mark_holdout.py` runs `MarkPreview` in two setups:
- **scanner**: the same setup as `detector_app` (1280 px, rotated and split fallbacks).
- **plain960**: the setup used for the 2026-10-01 evaluation.

Each photo is first shrunk to a long side of S pixels and saved as JPEG 0.98, as the client does with a crop. Close-up marks are about 530 px wide, but in a live 4K item crop they are about 170 px (scan of 2026-11-13). Shrinking to S = 1000 or 640 gives marks of about 130 or 85 px. This only approximates distance: it does not reproduce live blur, glare or motion.

How a photo is scored, at confidence t:
- A photo with a mark is **found** when a box at or above t overlaps the reviewed box at IoU ≥ 0.5.
- A **wrong box** is any box at or above t that overlaps no reviewed box.

The thresholds follow `container-tracks.js`: a score of 0.5 shows "possible mark", and 0.75 passes the mark check. Results are in `runs/detect/mark-baseline-2026-11-14/holdout.json` (gitignored).

## Results

| Setup | Long side (median mark px) | Found ≥ 0.5 | Found ≥ 0.75 (pass) | Wrong boxes ≥ 0.75 | No-mark photos passed |
|---|---|---|---|---|---|
| scanner | native (532) | 11/12 | 11/12 | 2 | 2/8 |
| scanner | 2000 (266) | 11/12 | 11/12 | 1 | 1/8 |
| scanner | 1000 (133) | 11/12 | 11/12 | 1 | 1/8 |
| scanner | 640 (85) | 11/12 | 9/12 | 0 | 0/8 |
| plain960 | native – 640 | 8/12 | 8/12 | 0 | 0/8 |

Check: plain960 at native size misses the Stella Artois mark (`20260928_181615.jpg`), as reported on 2026-10-01. The scanner fallbacks find that mark at 0.96.

## Errors

- **Missed at every size and in both setups:** `IMG_4607` (DM-REVIEW-002). This is a sharp, black-on-white "10¢ SG RETURN" mark on a water bottle, at most 0.46 in plain960. The mark is not small or faint, so the model has not learnt this print style, or this mark seen this close.
- **False marks at or above 0.75:**
  - the large round "9" on Buzzer 9% (0.76);
  - an embossed round "Sodium Free" badge (0.79).
- **Wrong boxes between 0.5 and 0.75:** an Instagram icon (0.63) and a round pregnancy-warning icon next to a real mark (0.57).

  The model treats round icons as candidate marks. These are the hard negatives to collect.
- At about 85 px, two marks drop below 0.75: the tracker shows them as "possible mark" but they do not pass.

## Reading

- The scanner setup finds 11 of 12 marks at sizes down to about 130 px. Its main weakness is false passes on round logos: 1–2 of 8 photos without a mark pass the mark check. Plain960 shows no false marks but misses a third of the marks.
- 20 photos from 8 product groups is small: one photo is 8 points of recall or 12 of false-pass rate. Some boxes were reviewed after seeing model proposals. Shrinking photos only approximates live crops. A real check needs live item crops saved from the scanner.
- For the next model: (1) add close-up and clean-print marks like DM-REVIEW-002; (2) add round-icon negatives (big numerals, embossed badges, social icons, warning pictograms); (3) compare against this table with the same script and manifest.
