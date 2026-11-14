# BCRS mark at live-scan distance (2026-11-14)

**Problem:** the scanner finds the BCRS mark only when the container is held very close to the webcam.

**Cause:** the scanner runs the mark model on each container crop at `imgsz=1280`, and Ultralytics letterboxes a smaller image *up* to that size.
- On a 1080p webcam, a can held at arm's length gives a crop about 300–550 px tall, with the mark about 25–45 px wide.
- That crop is enlarged 2–4×, so the mark reaches the model as a large, soft blob.
- The model was trained on sharp phone close-ups and misses it.
- A larger `imgsz` makes it worse and a smaller one makes it better, but a smaller one also finds more round emblems that are not the mark.

**Result:**
- **Inference fix:** finds far marks, but it does **not** meet "no more false marks". On the larger unseen set, false marks rise from 3 to 24. It ships as an option that is **off by default**, and the scanner's behaviour is unchanged.
- **Retraining:** two new rounds, v5 and v6, both find far marks on the holdout. Both fail on live webcam clips, because the Healthier Choice pyramid next to the barcode passes as a mark.
- **Best candidate: v4 seed 3001** (already trained in `deposit-mark-v4-2026-11-14.md`), **with the size floor at 320**.
  - Holdout at an 8% ratio, sharp: 10/12 at 24 px and 12/12 from 32 px (v3: 0/12 and 2/12).
  - With webcam blur: 3, 9 and 11 of 12 at 24, 32 and 40 px. v4 without the floor gets 0, 7 and 8; v3 gets 0, 0 and 1.
  - Passes at ≥ 0.75: no more false marks than v4 at 1280 on the holdout (1 wrong box, 1 no-mark), 0 on Pokka, 0 on the 573 live crops.
  - Switching needs a `configs/runtime-models.json` change, one argument in `detector_app`, and the user's approval.
  - Normal-distance detection is still unproven on real webcam marks (see Limits).

## What changed (working tree, not committed)

- `MarkPreview(min_input_size=None)`: when set, each pass uses `imgsz = min(input_size, max(min_input_size, crop long side rounded up to 32))`. A small crop is no longer blown up to 1280, and crops over 1280 px are unchanged. The rotated and half-crop retries use the whole crop's size, so each half is still zoomed in about 1.7× as before. Without this, marks of 110 px dropped from 143 to 131 found.
- `detector_app` does **not** pass it, so the scanner is unchanged. To try it, pass `min_input_size=320` where `detector_app.main` builds `MarkPreview`.
- `tests/test_mark_preview.py`: a new test covers the size rule.
- `scripts/evaluate_mark_distance.py`: the evaluation below.

## Method

`scripts/evaluate_mark_distance.py`, deployed model v3 (`deposit-mark-oct1-v3-960`), scanner setup (rotated and split fallbacks). Results are in `runs/mark-distance/` (gitignored).

- **Distance:** each photo is shrunk so its mark is W px wide, then padded with its mean colour so the mark is 8% of the crop's long side (`--ratio 0.08`). That is the ratio measured on the webcam can crops below. Without padding, the close-ups keep the mark at about 13% of the crop. That overstated the gain, because at 1280 a high-ratio crop is upscaled more than a real can crop.
- **`--webcam`:** adds a 0.7 px blur and JPEG 85 first, a rough stand-in for webcam softness. All runs then re-encode as the client's JPEG 0.98.
- **Sets:**
  - The frozen holdout (`deposit-mark-holdout-2026-11-14.jsonl`): 12 photos with a mark, 8 without.
  - The 2026-11-14 close-ups (`deposit-mark-closeups-2026-11-14-review.jsonl`): 167 with a mark, 29 without. v3 never trained on them, so they are a fair test for v3 only (v4 trained on them). v3 drafted 111 of the boxes before human review.
  - Close-up photos are pre-shrunk to 2400 px on load.
- **Live false marks:** container crops (container model at 640, conf 0.30, padded like `itemCrop`) from every 6th frame of the Pokka webcam footage. The Pokka can has no BCRS mark (user-confirmed). The frames were run at full size (167 crops) and shrunk 2.5× (164 crops, the can at about arm's length).
- **Thresholds:** as in `container-tracks.js`. A mark ≥ 0.5 is "possible", ≥ 0.75 passes. A mark is found when a box at that score overlaps the truth at IoU ≥ 0.5. A wrong box is any box at that score that overlaps no truth box.

## Results

### Close-up set (167 marks, 29 without): main result

Marks passed (≥ 0.75) at each mark width:

| Setup | 24 px | 32 px | 40 px | 64 px | 110 px | Wrong boxes ≥ 0.75 / ≥ 0.5 | No-mark photo × width passed ≥ 0.75 / ≥ 0.5 (of 145) |
|---|---|---|---|---|---|---|---|
| Before: 1280 | 18 | 57 | 94 | 134 | 143 | 3 / 17 | 3 / 3 |
| Floor 320 | **125** | **141** | **137** | 141 | 143 | **24** / 54 | **6** / 10 |
| Floor 480* | 120 | 141 | 138 | 140 | 131 | 21 / 59 | 6 / 14 |
| Floor 640* | 85 | 117 | 130 | 142 | 131 | 29 / 67 | 6 / 10 |

\*Floors 480 and 640 were run before the half-crop fix, which only changes the 110 px column.

**Raising the pass score does not rescue it.** Floor 320 at ≥ 0.9 still has 6 wrong boxes and 4 no-mark passes, against 3 and 3 today, and it finds fewer 64 px marks (77 against 134).

**What the new false marks are:** the contact sheet of the 32 and 40 px cases shows mostly round emblems next to the barcode, such as halal logos and warning pictograms. Some are loose second boxes on the true mark (harmless). Before, 0 photos with a mark had a wrong box at ≥ 0.75; with the floor, 12 do. No-mark photos that pass at some width rise from 1 to 2. An emblem beside the barcode is exactly where the verdict looks for the mark, so these could pass a can that has no mark.

### Holdout (12 / 8), mark at 8% of the crop

| Setup | 16 | 20 | 24 | 32 | 40 | 48 | 64 | 85 | 110 | 170 | Wrong ≥ .75 / ≥ .5 | No-mark ≥ .75 / ≥ .5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Before: 1280 | 0 | 0 | 0 | 2 | 9 | 10 | 11 | 11 | 11 | 11 | 3 / 12 | 2 / 9 |
| Floor 320 | 7 | 9 | 9 | 11 | 9 | 11 | 10 | 11 | 11 | 11 | 4 / 11 | 2 / 5 |
| Before, webcam blur | 0 | 0 | 0 | 0 | 1 | 3 | 8 | 9 | 11 | 11 | 1 / 7 | 1 / 3 |
| Floor 320, webcam blur | 2 | 3 | 8 | 9 | 9 | 9 | 10 | 10 | 11 | 11 | 2 / 6 | 1 / 3 |

Pokka crops (no mark) flagged ≥ 0.5 / ≥ 0.75:
- before: 0 / 0 at full size, 0 / 0 shrunk 2.5×;
- floor 320: 0 / 0 at full size, 0 / 0 shrunk 2.5×.

Fixed sizes on the unpadded holdout, before the ratio fix, followed the same order. At 32 px, 1920, 1600 and 1280 passed 0, 0 and 1 marks; 960, 640 and 480 passed 5, 5 and 7. Larger `imgsz` and upscaling the crop are the same lever, and they make it worse.

v4 seed 3001 with floor 320 (unpadded holdout) passed 11/11/12 at 24/32/40 px, against 3/7/9 at 1280. It flagged 7 Pokka crops ≥ 0.5, against 3. It is not scored on the close-up set because it trained on those photos.

### Real webcam frames (dented Coke Zero, `WIN_20261114_16_37_47_Pro.mp4`)

The footage is close range, with the face filling the frame. The Coke Zero mark (white ring with arrows on red, under the barcode) faces the camera in frames 520, 560, 600 and 960. Hand-boxed, it is **73–88 px** wide, about 8% of the 931–1079 px container crop. Neither v3 nor v4 scores it ≥ 0.25 in any of the four frames, at 1280 or 640, on the can crop or on a crop 4× the mark.

**Size is not the cause there.** The sharp phone photo `phone/20.jpg` of the same mark scored only 0.44 (`damaged-set-readers-2026-11-14.md`). This mark design is weak in the model at any distance, and the can is dented.

## Retraining for far marks (v4, v5, v6)

All three runs keep the scanner setup (1280, rotated and split fallbacks, no floor). The model is picked by validation mAP50-95 before any holdout or live scoring.

**Gate, fixed before v6 was scored:** passes ≥ 0.75 on the live crops and on Pokka must not exceed v4 at 1280. Otherwise stop and recommend v4.

- **v4 seed 3001:** v3 plus the 196 close-ups. It was not trained for distance.
- **v5** (`scripts/build_mark_dataset_v5.py`, `scripts/train_mark_v5.py`):
  - v4 plus 3 shrunken copies of every photo, with the mark 18–56 px wide;
  - half the copies padded with flat colour to a 6–10% mark ratio, half softened with blur and JPEG;
  - 86% of the copies hold a mark.
  - Seeds 3001–3003, validation mAP50-95 0.745 / 0.731 / 0.742.
- **v6** (`scripts/build_mark_dataset_v6.py`, `scripts/train_mark_v6.py`), the v5 fix:
  - for each mark photo, 2 copies plus 2 copies of the largest strip that excludes the mark (barcode and other emblems kept), so 46% hold a mark;
  - the mark is 24–56 px; there is no padding.
  - Seeds 3001–3003, validation 0.734 / **0.755** / 0.753, so seed 3002 is the pick.
- **Live crops:** 573 container crops from every 3rd frame of unlabelled webcam clips, treated as having no BCRS mark:
  - `single-item-2026-11-06/Video/metal_can__{bandung,fnn,qoo}__1.mp4` and `other__empty-hands__{1,2}.mp4`;
  - `empty-hands-2026-11-14/WIN_*.mp4`.
  - Checked by eye: the Bandung can shows the round Healthier Choice pyramid beside the barcode, and so does one F&N crop.
  - The Qoo can and the rest of the F&N can were not checked at a resolution that rules out a BCRS mark. If either carries one, 0 flagged there is a live miss, not a clean result.
  - Any flagged crop is a false mark. Flagged crops are saved under `runs/mark-distance/live-*-crops/`.

Holdout at a mark ratio of 8%, marks passed (≥ 0.75) of 12:

| Model | 16 | 20 | 24 | 32 | 40 | 48 | 64+ | Wrong ≥ .75 | No-mark ≥ .75 | Pokka 2.5× ≥ .5 / ≥ .75 |
|---|---|---|---|---|---|---|---|---|---|---|
| v3 (deployed) | 0 | 0 | 0 | 2 | 9 | 10 | 11 | 3 | 2 | 0 / 0 |
| v4 s3001 | 0 | 1 | 7 | **12** | 12 | 12 | 12 | 1 | 1 | 2 / 0 |
| v4 s3001, floor 320 | 2 | 5 | 10 | 12 | 12 | 12 | 12 | 1 | 1 | 5 / 0 |
| v5 s3001 | 12 | 12 | 12 | 12 | 12 | 12 | 12 | 10 | 0 | ≥ .75: 0–4 across seeds |
| v6 s3002 | 11 | 11 | 12 | 12 | 12 | 12 | 12 | 0 | 0 | 2 / 0 |
| v4 s3001, webcam blur | 0 | 0 | 0 | 7 | 8 | 9 | 12 | 0 | 0 | |
| v4 s3001, floor 320, webcam blur | 1 | 2 | 3 | 9 | 11 | 12 | 12 | 0 | 0 | 5 / 0 |
| v6 s3002, webcam blur | 8 | 9 | 11 | 11 | 12 | 12 | 12 | 0 | 0 | 2 / 0 |

Live crops (573, no BCRS mark) flagged ≥ 0.5 / passed ≥ 0.75:

| Model | Flagged / passed |
|---|---|
| v3, 1280 | 0 / 0 |
| v3, floor 320 | 0 / 0 |
| v4 s3001, 1280 | **0 / 0** |
| v4 s3001, floor 320 | 0 / 0 |
| v5 s3001 / s3002 / s3003 | 156 / 13, 145 / 33, 97 / 16 |
| v6 s3001 / **s3002** / s3003 | 31 / 28, **12 / 3**, 79 / 26 |

**v6 fails the gate (3 passes against 0), so v4 is the recommendation.**

**v4 with floor 320 was then checked against a rule fixed before scoring:** passes at ≥ 0.75 (wrong boxes, no-mark, Pokka, live) must not exceed v4 at 1280. It passes:
- 1 / 1 / 0 / 0 against 1 / 1 / 0 / 0;
- only "possible" flags at ≥ 0.5 rise, for example Pokka 5 against 2.
- Caveat: on v3, the floor's extra false marks appeared on the close-up set, which v4 trained on and so cannot be scored on.
- The v6 seed 3002 passes are all the Healthier Choice pyramid on the Bandung can, scored 0.75–0.84.
- That emblem is 85–95 px wide in those crops, so it is not a small-size confusion. That is consistent with the small-mark copies teaching the model that a round emblem with a stacked inner pattern is a mark, though two rounds cannot show this for certain.
- The v5 hits were the same emblem plus face crops, where the container model had boxed the person.
- A rendered size check of the BCRS mark against that emblem, both blurred, shows them nearly indistinguishable below about 24–32 px. Separating them at range needs labelled emblem negatives, not more synthetic shrinking.

### First real arm's-length clip (Coke Zero, `WIN_20261114_22_52_44_Pro.mp4`)

The clip is 1080p, 768 frames, with the can held up at about arm's length. Container crops are about 270–420 × 590–650 px, and the BCRS mark below the barcode is **32–53 px** wide, most often about 43 px.

On container crops from every 3rd frame (301 crops), passed (≥ 0.75) / flagged (≥ 0.5):

| Model | Passed | Flagged |
|---|---|---|
| v3 at 1280 (old runtime) | 0 | 0 |
| v4 at 1280 | 0 | 2 |
| **v4 floor 320 (new runtime)** | **24** | **43** |

- Checked by eye on a sample: the passes sit on the real mark.
- One flag is a false "possible" box on the hand (frame 255, 0.61), which is below the pass score.
- Not every frame shows the mark face-on, so 24 is not a recall figure.
- This is the first real evidence that the floor, not the retrain, is what finds the mark at this distance.

The second clip (`WIN_20261114_23_08_56_Pro.mp4`) shows the same can at a similar distance, held higher and more tilted, with fingers often near the mark. The mark is 32–50 px, and 221 crops were scored:
- **v3 at 1280:** 0 passed, 0 flagged.
- **v4 at 1280:** 0 passed, 1 flagged.
- **v4 with floor 320:** 4 passed, 26 flagged.

The passes and the sampled flags sit on the real mark. One 0.51 flag (frame 681) is a tall box, likely the hand, and is below the pass score. Most flags score 0.50–0.73, and the marks at 32–36 px (frames 72–90) all fall in that range. Around 33 px on a tilted can is where v4 with the floor starts to fall short of 0.75.

The no-mark clip (`WIN_20261114_23_33_44_Pro.mp4`) shows a green tea can with no BCRS mark, per the user. It is at the same distance and also carries a round halal logo. Results on 318 crops:
- **v4 with floor 320 (runtime):** 0 passed, 0 flagged.
- **v4 at 1280:** 0 passed, 0 flagged.
- **v3 at 1280:** 0 passed, 2 flagged.

A fourth clip (`WIN_20261114_23_38_28_Pro.mp4`) shows the Coke Zero can held overhead, a little further back. The mark is 28–44 px, and the can's front carries the Healthier Choice pyramid. Results on 236 crops, passed / flagged:
- **v4 with floor 320 (runtime):** 4 / 11. Every box, checked by eye, sits on the real BCRS mark; one at 0.51 is loose.
- **v4 at 1280:** 2 / 8, all on the real mark.
- **v3 at 1280 (old runtime):** 1 / 5. Four of its flags, including its only pass (0.80), are on the **Healthier Choice pyramid**, not the BCRS mark. That is the same emblem that sank v5 and v6. v4 with the floor never fires on it in this clip.

So on real arm's-length footage, the new runtime finds the mark on the Coke Zero can and stays silent on this can. That is one can each way, and the 1 m distance is still untested.
- The clip has no no-mark container, so it says nothing about false marks.

## Speed

A far crop (180 × 300 px) on CPU with the ONNX model takes 4.4 ms with floor 320, against 38 ms at 1280.

## Limits

- **No labelled normal-distance webcam set exists.** The size curve comes from phone close-ups that were shrunk and padded, and webcam softness is only approximated. Arm's-length clips (about 5 containers with a mark, 5 without) were requested into `data/raw/mark-distance-2026-11-14/`.
- The 8% ratio comes from one can. Bottles and other cans differ.
- Floor sizes were compared on these same sets. No separate selection set was held back.
- **The live crops contain no real BCRS mark,** so they measure false marks only. v4's 0 / 0 there does not show that it finds a real webcam mark at arm's length. v4 also trained on the close-up set, so it is not scored there.
- The v6 gate is a single comparison: 3 against 0 crops, all from one can. The same emblem is the problem in every v5 and v6 seed.
- `evaluate_mark_holdout.py`, `evaluate_damaged_set.py` and `check_dent_readability.py` still run the 1280 setup. They match the app as long as the floor stays off.

## Next

1. **Done (user approved), not committed:** `bcrs_mark` now runs v4 seed 3001 with `min_input_size=320`.
   - `configs/runtime-models.json` points at `runs/detect/deposit-mark-v4-1280-seed3001/weights/best.pt` (sha256 `a7ff7038…`). `detector_app.main` passes `min_input_size=320`, and the README table is updated.
   - `best.onnx` was exported with `scripts/export_onnx.py --roles bcrs_mark`. On CPU it scores the same as the `.pt`: webcam-blur holdout 3/9/11/12 at 24/32/40/48 px, 0 wrong at ≥ 0.75.
   - Still to do: one live scanner session, as `deposit-mark-v4-2026-11-14.md` asks. The local `.claude/launch.json` entry `scanner-catalog-retrain` still passes v3 explicitly.
   - To roll back: restore the v3 path and hash in the manifest and drop the argument. Without the floor, v4 at 1280 is marginal at 24–40 px under blur.
2. **Record the arm's-length clips** into `data/raw/mark-distance-2026-11-14/with-mark/` and `.../no-mark/`:
   - about 5 containers with the mark and 5 without, including the Bandung can;
   - at arm's length and at about 1 m, 1080p webcam, about 10 s each.
   - These are the only way to prove the mark is found at normal distance.
3. **Before another far-mark retrain, label emblem negatives:** the Healthier Choice pyramid, halal logos, pictograms and the Coke-style red/white mark, from photos that are not the evaluation clips. v5 and v6 show that shrunken copies alone teach those emblems as marks.
4. v4 still misses the dented Coke Zero mark at any size. That needs Coke-style mark labels.
