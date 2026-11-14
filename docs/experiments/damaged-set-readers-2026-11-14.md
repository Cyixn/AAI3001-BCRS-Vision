# First real damaged containers vs. the scanner's readers — 14 November 2026

Follow-up to [synthetic-dents-2026-11-14](synthetic-dents-2026-11-14.md). Eligibility
rule: not eligible if damage hinders **either** the BCRS mark **or** the barcode.

## Data

`data/raw/damaged-2026-11-14/` (git-ignored):

- `phone/1.jpg`–`11.jpg`: one Pokka jasmine green tea can, shown intact
  (2, 6, 10, 11), dented (1, 3, 5) and crushed/folded (4, 7, 8, 9). These are
  the chat copies, resized to 2000 px long side with EXIF stripped, not the
  phone originals.
- `webcam/WIN_20261114_16_36_58_Pro.mp4`: 32 s, 1080p, the crushed Pokka can.
- `webcam/WIN_20261114_16_37_47_Pro.mp4`: 46 s, 1080p. A dented Coke Zero can
  until about frame 1100, then the crushed Pokka can again.

Draft labels are in `data/annotations/damaged-set-2026-11-14-draft.jsonl`
(`label_status: draft`). They are not confirmed and **not frozen**.

## Method

`scripts/evaluate_damaged_set.py --device 0` copies the live pipeline:

1. The container model (`mix25negreal-s-seed3003`) runs at 640 px, conf 0.30.
   This is simpler than the app's tiled and rotated search.
2. Each box is padded as in `detector.js itemCrop` (7% x, 4% y).
3. The mark detector (mark-v4, 1280, with fallbacks) and the barcode reader
   (`_barcode_detail`) run on each crop.

It uses all 11 photos and every 6th video frame (388 frames). A mark counts only
at confidence ≥ 0.5, which is the `container-tracks.js` threshold. Output goes to
`runs/damaged-set-readers/records.jsonl`.

## Results

| | Pokka, phone (11) | Pokka, webcam (195 frames) | Coke Zero, webcam (184 frames) |
|---|---|---|---|
| Container found | 10/11 (folded can 9 missed) | 137/195 | 165/184 |
| Called `plastic_bottle` | 0 | 63 item boxes | 46 item boxes |
| Mark ≥ 0.5 | 0 | 4 frames, all false | 9 frames, all false |
| Barcode decoded | 0 | 0 | 2 frames (`9551022470490`) |

- **No real BCRS mark was found, and the scanner raised 13 false ones.** All
  13 detections at ≥ 0.5 were on fingers, foil glare, background or the Coke
  script (contact sheet checked by eye). If these cans carry no BCRS mark,
  the detector's correct answer is "none", and the false hits are the risk:
  each one would show a crushed can as "mark seen".
- **Crushed cans are often called bottles.** About a third of the Pokka boxes,
  and most boxes in the second video's Pokka segment, came out as
  `plastic_bottle`. The fully folded can in photo 9 was not detected at all.
  Condition models are routed by class, so a crushed can would get the bottle
  model.
- **The barcode was almost never read, even intact.** Photo 2 shows a clear,
  undamaged barcode. It does not decode from the full photo or the container crop,
  but it does decode from a tight crop around the barcode. Small and
  vertical barcodes on a whole-can crop are a reader limit, not damage.
  This matches the 54% barcode rate on undamaged close-ups in the dent check.

## Coke Zero phone photos (added later the same day)

The user confirmed that **the Pokka can has no BCRS mark** but the Coke Zero
can does. On the Coke Zero can it is a round mark with arrows around the
deposit value, at the bottom next to the barcode. Nine phone photos of the
dented and twisted Coke Zero can were added as `phone/12.jpg`–`20.jpg`.
The mark faces the camera in 12, 15, 16 and 20.

| Photo | Mark, by eye | Mark detector, can crop | Mark detector, tight crop (400 / 700 px) | Barcode decoded |
|---|---|---:|---|---|
| 12 | creased by a fold | none | none / none | no |
| 15 | creased by a dent | none | none / none | no |
| 16 | crease across it | none | none / none | no |
| 20 | flat, readable | 0.44 (below 0.5) | none / **0.67** | no |

- **This fits the eligibility rule.** The detector misses all three
  creased marks, even on tight crops, and finds the one flat mark. In the
  app, that flat mark still falls below the 0.5 cut-off on a whole-can
  crop: it is about 100 px across in a 1500 × 2000 photo.
  `runs/damaged-set-readers/coke-deposit-mark.jpg` shows the four marks.
- **No Coke Zero barcode decoded in any photo**, including 15 and 16, where
  the bars are mostly flat. With the intact Pokka barcode also failing, a
  failed read cannot be credited to damage alone.
- The container model called two of the nine photos (15, 20) `plastic_bottle`.

Draft labels for 12–20 are in the draft file. Pokka rows now carry
`mark_obstructed_by_damage: not_printed` and `eligible: false`.

## Limits

- This is two physical cans. It cannot be used as a test set yet.
- False-mark contact sheet: `runs/damaged-set-readers/false-marks.jpg`.
- Frame ranges in the draft labels are approximate. Per-frame obstruction is not
  labelled.
- The container step simplifies the app (no tiles, rotations or tracking).
