# Dataset record: synthetic multi-item container scenes

## Identity

- Dataset: `container-multi-v1` (local, Git-ignored, 1.3 GB)
- Date: 2026-11-03
- Builder: `scripts/build_container_multi_dataset.py` (seed 3001), tests in
  `tests/test_multi_dataset.py`
- Source: `container-drive-v2-negatives` (the deployed model's training data)
- Why: every labelled photo holds one container, so recall on the 35 test photos is
  saturated (35/35 in the full scanner) and multi-item scenes, the batch-screening use
  case, have never been measured.

## Method

Each single-box source photo is cut out with OpenCV GrabCut seeded by its box. The
largest component is kept and holes are filled. A cut-out that covers less than half its
box, or spans under 70% of its width or height, falls back to a rounded box. Close-up
logo crops are skipped because they leave no background to cut out from.

Each pasted item is augmented: scaled, tilted ±12° (or laid down at 90°/270° ±10°
with probability 0.2), given brightness 0.75–1.25, contrast 0.8–1.2 and saturation
0.85–1.15, blurred with probability 0.3, and pasted with a soft drop shadow. Items are
not mirrored, because mirroring reverses label text and Ultralytics already flips during
training. A paste is rejected if it covers more than 25% of another box. Every scene
holds 2–8 boxes, and boxes come from each cut-out's mask after the transform.

Backgrounds are either no-container webcam frames (items 12–45% of frame height) or a
real photo from the same split that keeps its own labelled item (pasted items
0.6–1.2x that item's height). A photo is used as a background only if its box covers no
more than 35% of the photo.

## Splits and leakage

| Split | Items from | Frame backgrounds | Scenes | Bottles | Cans |
|---|---|---|---|---|---|
| train | source train (943 items) | clip1-person, clip3-room, clip4-dim-room | 1200 | 2654 | 2339 |
| val | source val (16 items) | held-out clip2-person, clip5-dim-room | 60 | 227 | 74 |
| test | source test (35 items) | held-out clip2-person, clip5-dim-room | 150 | 377 | 355 |

- Output train and val also hold the unchanged source images (1171 and 16), so
  `dataset.yaml` retrains on both. Output test holds only the new scenes.
- The builder fails unless train shares no source file name and no image SHA-256 with
  val or test. `scenes-<split>.jsonl` lists each scene's background and items.
- Val and test share the two held-out clips as backgrounds (different frames, same
  rooms), but their items are disjoint. Val can still pick seeds, but it is not
  independent of test's backgrounds.

Items per scene (2 to 8): train 301/254/184/149/123/102/87, test 20/24/22/23/26/19/16.

Cut-outs: test 32 GrabCut, 3 rounded box; val 16 GrabCut; train 713 GrabCut, 230
rounded box.

## Checks

- All 35 test and 16 val cut-outs were inspected. After hole filling they are clean,
  except: `C04-NEXT-033` falls back to a rounded box; four lying cans (`DRIVE-1026-005`,
  `-009`, `-012`, `-015`) keep part of their table shadow, so their boxes are slightly
  large; `C02-P50-04` (clear bottle) is a rounded box with some background.
- A contact sheet of 16 test scenes showed correct classes and tight boxes.

## Limits

- This is a synthetic test of multi-item scenes, not real ones. Items float on webcam
  backgrounds with no real table, contact or occlusion. It shows whether the model finds
  several items of the right size, not real batch-screening accuracy. A small real
  multi-item photo set is still needed before quoting numbers on the poster.
- Test reuses 35 items (about 6 product families) about 21 times each, so scenes are
  correlated.
- Some items are pasted over the person's face. The scanner's YuNet face filter may
  drop those boxes, so check face-overlap misses separately when scoring the scanner.
- 230 of 943 train cut-outs (24%) are rounded boxes, mostly where GrabCut covered less
  than half the box. They were not inspected; they may teach rectangular edges.
- Held-out clips 2 and 5 were the empty-frame checks for earlier models. They are still
  out of training, but are now also used as test backgrounds.

## Baseline: deployed model on the multi-item test split

Model `drive-v2-negatives-seed3002` (`.pt`, GPU). A box counts when it has the right class
and IoU ≥ 0.5 (`evaluate_container_scanner.match_image`).

- Full scanner: `scripts/compare_detection_resolution.py --sizes 960 --repeats 1`, so the
  same 2560 px still upload, 960 px bulk call and 0.30 display threshold as hosted.
  Output `runs/detect/multi-v1-test-scanner.json`.
- Single call: one `predict` at 640 px, confidence 0.30, plus Ultralytics `val` on the test
  split. Output `runs/detect/multi-v1-test-raw.json` (scratch script).

| Path | Found / 732 | Recall | False boxes | Precision | Scenes exactly right / 150 |
|---|---|---|---|---|---|
| Single call, 640 px | 150 | 0.20 | 64 | 0.70 | 4 |
| Full scanner | 509 | 0.70 | 126 | 0.80 | 35 |

Ultralytics `val` (single call): P 0.588, R 0.359, mAP50 0.392, mAP50-95 0.314.

On the 35 single-item photos the same scanner finds 35/35. With several items it misses 3
in 10.

**A single call rarely returns more than two boxes.** On scenes with 2–8 items it gave
0 boxes on 34 scenes, 1 on 51, 2 on 39 and 3–5 on 26. The model has only seen one container
per photo. The scanner's 38 extra views are what bring recall up to 0.70.

Full-scanner hits by group:

| Group | Found | Recall |
|---|---|---|
| Bottles | 253 / 377 | 0.67 |
| Cans | 256 / 355 | 0.72 |
| 2–3 items per scene | 85 / 112 | 0.76 |
| 6 items | 101 / 156 | 0.65 |
| 7–8 items | 175 / 261 | 0.67 |
| Box under 10% of image height | 36 / 49 | 0.73 |
| Box 10–20% | 135 / 220 | 0.61 |
| Box 20–35% | 211 / 285 | 0.74 |
| Box 35% or more | 127 / 178 | 0.71 |
| Lying down | 106 / 150 | 0.71 |
| Webcam background, person | 334 / 459 | 0.73 |
| Webcam background, dim room | 126 / 187 | 0.67 |
| Real photo background | 49 / 86 | 0.57 |

Why the 223 misses happened:

| Cause | Misses |
|---|---|
| Boxed, wrong class (bottle called can 73, can called bottle 38) | 111 |
| No box at IoU ≥ 0.5 at any pipeline stage | 106 |
| Removed by refining or merging | 6 |
| Removed by the face filter | 0 |

- Wrong-class misses cluster on the C04-NEXT Pokka bottles shown from the back or side
  (nutrition panel and barcode), e.g. `C04-NEXT-039` 17 times, `-037` and `-042` 12 each.
- Of the 106 never boxed, 84 had no detection near them (IoU < 0.1) and 14 sat inside a
  larger box covering several items.
- A sample of 24 missed crops showed clean, clearly visible cut-outs, often next to
  another item or over a hand or face. They do not look like paste artefacts.

## Retrain on `container-multi-v1` (not deployed)

Same recipe as the deployed model, so only the data changes: from
`pilot50-yolo26n-seed3001/weights/best.pt`, 50 epochs (patience 15; all ran 50), 640 px,
batch 8, seeds 3001–3003 (`runs/detect/multi-v1-seed<seed>`). All scoring uses the full
scanner settings above (2560 px still, 960 px bulk, 0.30 threshold) on GPU. "Empty frames"
counts no-container frames that get any box: held-out clip 2 (87), held-out clip 5 dim room
(46) and the 27 older face frames. Output `runs/detect/multi-v1-retrain-comparison.json`.

| Run | Multi: found / 732 | Multi: false | Multi: recall / precision | Multi: exact / 150 | One call: found / false | 35 photos: bottle /17, can /18, false | Empty frames boxed / 160 |
|---|---|---|---|---|---|---|---|
| deployed (negatives seed 3002) | 509 | 126 | 0.70 / 0.80 | 35 | 150 / 64 | 17, 18, 5 | 22 (13, 2, 7) |
| multi seed 3001 | 595 | 192 | 0.81 / 0.76 | 33 | 572 / 272 | 17, 14, 6 | 58 (20, 22, 16) |
| multi seed 3002 | 589 | 218 | 0.80 / 0.73 | 33 | 580 / 287 | 16, 16, 10 | 47 (35, 5, 7) |
| multi seed 3003 | 624 | 152 | 0.85 / 0.80 | 50 | 577 / 244 | 17, 9, 18 | 55 (30, 0, 25) |

Ultralytics `val` on the multi test split (single call): mAP50 0.765 / 0.765 / 0.822 for
seeds 3001–3003, against 0.392 for the deployed model.

**This fails the success criterion.** Multi-item recall rises (full scanner 0.70 → 0.80–0.85;
one call 150 → about 575 of 732), but every seed loses cans on the real 35 photos (18 → 9–16)
and boxes two to three times as many empty frames. Precision on multi scenes does not improve.

Likely causes, not tested:

- The 1200 synthetic scenes are half of train and outweigh the 1171 real photos, so the
  model learns the pasted look. Cans fail most on the real photos.
- No-container frames drop from about 6% to 3% of train. The same rooms also appear as
  backgrounds behind pasted items, which teaches the model to look for objects in them.
- The deployed model's empty-frame count here (22 of 160) is higher than the 3 of 114 in
  `catalog-negatives-retrain-2026-10-27.md`, because that note scored the live path and this
  one scores the full still scanner. Compare only within this table.

## Retrain with a 25% synthetic mix (`mix25`, not deployed)

Dataset `data/processed/container-multi-v1-mix25` (local, hardlinks): the same val and test,
all 1171 real train images, and 390 of the 1200 train scenes (random, seed 3001; list in
`subset.json`). Scenes are 25% of train, and no-container frames are 4.7% (full mix 3%,
deployed 6%). Same recipe and scoring as above; seed 3002 stopped early at epoch 48.

| Run | Multi: found / 732 | Multi: false | Multi: recall / precision | Multi: exact / 150 | One call: found / false | 35 photos: bottle /17, can /18, false | Empty frames boxed / 160 |
|---|---|---|---|---|---|---|---|
| deployed | 509 | 126 | 0.70 / 0.80 | 35 | 150 / 64 | 17, 18, 5 | 22 (13, 2, 7) |
| mix25 seed 3001 | 602 | 153 | 0.82 / 0.80 | 46 | 577 / 296 | 17, 14, 12 | **3** (1, 0, 2) |
| mix25 seed 3002 | 560 | 272 | 0.77 / 0.67 | 20 | 528 / 340 | 17, 15, 10 | 118 (55, 40, 23) |
| mix25 seed 3003 | 587 | 206 | 0.80 / 0.74 | 33 | 550 / 309 | 16, 17, 15 | 77 (29, 30, 18) |

Ultralytics `val` on the multi test split: mAP50 0.784 / 0.719 / 0.766.

**This also fails.** Seed 3001 is the best run so far on multi scenes and empty frames, but it
still loses 4 cans on the real photos and draws 12 false boxes there (deployed: 5). The other
two seeds box most empty frames. As in the negatives retrain, the empty-frame result depends
heavily on the seed.

**Every lost can on the 35 photos is boxed but called a bottle**, with the box at IoU
0.72–0.97 and confidence 0.5–0.9. For mix25 seed 3001: `C02-P50-09` and the lying cans
`DRIVE-1026-004`, `-008`, `-012`. For full-mix seed 3003, the same four plus `C04-NEXT-043`
to `-047`. Finding the containers is solved; the remaining problem is telling cans from
bottles.

## Why real cans become bottles

- **Not the lying pastes.** The failing photos are slim 325 ml cans (Vida, Pokka) shot from
  above, with tall, narrow boxes (width/height 0.38–0.46) like a bottle's. Squat cans
  (about 0.8) still pass.
- **These products are unseen by design.** Vida and the C02/C04 test cans are held-out test
  products, so every model has to generalise to them.
- **The decision is all-or-nothing and depends on the run.** One plain call at 640 px,
  best score per class among boxes at IoU ≥ 0.5 with the truth, on the 18 test cans:

  | Model | Called can | Called bottle | Weak or split |
  |---|---|---|---|
  | pilot50 (start of every run) | 0 | 12 (0.28–0.87) | 6 (all scores < 0.25) |
  | deployed (negatives seed 3002) | 17 | 1 (`DRIVE-1026-012`) | 0 |
  | mix25 seed 3001 | 12 | 6 | 0 |
  | multi seed 3003 | 8 | 9 | 1 (`C02-P50-06`: can 0.69, bottle 0.73) |

  In the three fine-tuned models, an image almost always gets about 0.9 for one class and
  about 0 for the other, so this is rarely a close call. The
  starting model calls almost all slim cans bottles. The deployed model learned "can" during
  its own fine-tune, and its sibling seeds already lost one to three cans (catalog-negatives
  note: 16 and 15 of 18). The scanner's extra views rescue `DRIVE-1026-012` for the deployed
  model, which is why it scores 18/18.
- **The scenes add more of the pattern that slim means bottle.** Among slim scene boxes
  (width/height < 0.5) 27% are cans, against 31% in real train. In absolute terms, scenes add
  777 slim bottles but only 288 slim cans. Kaggle cans, 1894 of the 2339 pasted cans, are
  slim only 5% of the time. That adds weight to the shape cue, but every run has the same
  real data, so the main cause is the fragility above, not the scenes alone.

## Fine-tune the deployed model on `mix25` (`ft-mix25`, not deployed)

Date: 2026-11-04. From `drive-v2-negatives-seed3002/weights/best.pt` on `mix25`, 20 epochs
(patience 10; seed 3001 stopped at 19), AdamW lr 0.0005 (the earlier runs' automatic choice was
AdamW 0.00167), 1 warm-up epoch, otherwise as above. Scratch script, not in the repo. Same
scoring. "Slim cans" is the one-call check from the section above, over the 18 test cans.

| Run | Multi: found / 732 | Multi: false | Multi: recall / precision | Multi: exact / 150 | 35 photos: bottle /17, can /18, false | Empty frames boxed / 160 | Slim cans: can / bottle |
|---|---|---|---|---|---|---|---|
| deployed | 509 | 126 | 0.70 / 0.80 | 35 | 17, 18, 5 | 22 | 17 / 1 |
| ft-mix25 seed 3001 | 595 | 214 | 0.81 / 0.74 | 32 | 17, 12, 21 | 140 (67, 46, 27) | 12 / 6 |
| ft-mix25 seed 3002 | 604 | 205 | 0.83 / 0.75 | 37 | 17, 17, 20 | 143 (73, 43, 27) | 14 / 4 |
| ft-mix25 seed 3003 | 572 | 266 | 0.78 / 0.68 | 22 | 13, 18, 41 | 136 (71, 38, 27) | 17 / 1 |

The slim-can check for the earlier runs, with the same rule (higher class wins; "weak" if both
are below 0.25), can / bottle / weak: multi seeds 9/8/1, 12/5/1, 8/10/0; mix25 seeds 11/6/1,
13/4/1, 12/5/1.

**This is the worst result so far.** Starting from the deployed model keeps slim cans better
on average (seed 3003 matches the deployed 17/18), but every seed boxes almost all empty frames
and draws 20–41 false boxes on the 35 photos.

What the false boxes are (seed 3002 on held-out clip 5): 44 boxes, all "bottle", median
confidence 0.41, median 10% of the frame. Most sit on the long curtain rail at the top of the
frame, or are wide boxes over the chair, sofa and person. All held-out frames come from the
same room as the train backgrounds. In `mix25` that room appears behind pasted items in many
more images than the 74 plain no-container frames, so the model learns that the room
contains items. The deployed model had learned the opposite, and this fine-tune undid it.

An earlier, undocumented fine-tune of the deployed model on clip 4 dim-room frames
(`runs/detect/dimneg-ft-comparison.json`; SGD lr 0.001, 15 epochs) failed the same way:
13–14 of 18 cans, 102–106 of the 114 older empty frames boxed, clip 5 perfect.
Fine-tuning the deployed model has now failed twice.

## Retrain with more empty frames (`mix25-neg`, not deployed)

Dataset `data/processed/container-multi-v1-mix25-neg` (local, hardlinks; rule in
`negatives.json`): `mix25` plus more train-room no-container frames, so each room has more
plain frames than scenes. Clip 1 is repeated 3x (126 frames against 87 scenes), clip 3 2x
(64 against 57), and all clip 4 frames are added (46 frames plus the 187 `clip4-dim-views`
crops, 233 against 99). Held-out clips 2 and 5 stay out. Train has 1910 images, of which
423 (22%) are empty frames. Trained from pilot50 with the original recipe (seed 3001
stopped at epoch 45).

| Run | Multi: found / 732 | Multi: false | Multi: recall / precision | Multi: exact / 150 | 35 photos: bottle /17, can /18, false | Empty frames boxed / 160 | Slim cans: can / bottle / weak |
|---|---|---|---|---|---|---|---|
| deployed | 509 | 126 | 0.70 / 0.80 | 35 | 17, 18, 5 | 22 (13, 2, 7) | 17 / 1 / 0 |
| mix25-neg seed 3001 | 531 | 276 | 0.73 / 0.66 | 24 | 17, 15, 16 | 51 (31, 0, 20) | 9 / 8 / 1 |
| mix25-neg seed 3002 | 559 | 298 | 0.76 / 0.65 | 14 | 16, 15, 14 | 49 (48, 0, 1) | 8 / 9 / 1 |
| mix25-neg seed 3003 | 577 | 182 | 0.79 / 0.76 | 40 | 17, 15, 12 | **11** (8, 0, 3) | 15 / 3 / 0 |

Ultralytics `val` on the multi test split: mAP50 0.777 / 0.735 / 0.733.

**This also fails.** In-room empty frames work for the room they come from: no seed boxes any
held-out clip 5 frame (dim room, the same room as the added clip 4 frames). They did not carry
over to held-out clip 2 (person) for two seeds, even with clip 1 (same person, same room)
repeated 3x. Every seed still loses 3 cans on the 35 photos, draws 12–16 false boxes there,
and has lower multi-item precision than the deployed model. Seed 3003 is the closest so far:
fewer empty frames boxed than the deployed model (11 against 22) and recall 0.79 against
0.70, but it still misses 3 real cans.

## Where this leaves the multi-item work

No retrain is deployable, and the deployed model stays. Four variants and twelve runs show
the same pattern:

- Multi-item recall always improves (0.70 → 0.73–0.85), because the model learns to return
  several boxes per call.
- Something always gets worse: slim cans on the 35 real photos, false boxes there, or empty
  frames. Which one depends heavily on the seed.
- The deployed model's 18/18 slim cans looks like a fortunate seed, not a stable property.
  Its sibling seeds and every retrain lose 1–9.

More tuning of synthetic scenes is unlikely to settle this. The gaps are in the data: too
few slim-can examples, and empty-frame and scene backgrounds that all come from one or two
rooms. The test splits also share those rooms.

## Next

1. Collect real data instead of tuning the synthetic mix further:
   - about 20 real multi-item photos for a held-out test, so results are not judged on
     synthetic scenes alone;
   - more slim-can photos (Vida-like 325 ml) for train;
   - no-container clips in other rooms.
2. With that data, rerun the best recipe so far (`mix25-neg`, from pilot50) and pick a model
   by the median of 3 seeds, not the best seed.
3. Only then re-test whether the scanner needs all 38 extra views.
3. Only once a model keeps 35/35 and the empty-frame count: re-test whether the scanner still
   needs all 38 extra views. A one-call recall near 0.79 suggests it might not, which would cut
   the 2.5 s per photo.
