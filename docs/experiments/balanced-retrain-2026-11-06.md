# Retrain with real multi-item photos, scored on the balanced test sets (2026-11-06)

Follows "Data still needed" in scanner-view-study-2026-11-06.md: the 84 multi-item photos have now been reviewed, and the 24 test photos are part of the balanced test sets.

Code: scripts/build_real_multi_mix.py (new), `--real-multi` in scripts/train_box_type.py, and `--balanced` / `--real-multi` in scripts/evaluate_detection_metrics.py (pipeline mode). The deployed scanner is unchanged.

Outputs (gitignored): data/processed/container-multi-v1-mix25-neg-real/, runs/detect/mix25negreal-seed300{1,2,3}/, runs/box_type/box-type-v2-real/, runs/detect/balanced-retrain-2026-11-06.json.

# What was retrained

- **Detector `mix25-neg-real`**: the `mix25-neg` dataset plus the reviewed real multi-item train photos. Layouts S1-S4 (48 photos, 285 boxes) are repeated 3x in train, giving 144 of 2054 train images. Layout S5 (12 photos, 73 boxes) goes to val, so selection sees real multi-item photos. The 24 test photos (F1, F2, T1, T2) are not used. The recipe is the same as `mix25-neg` (its args.yaml from pilot50, 50 epochs, 640 px), with seeds 3001-3003. All three ran all 50 epochs.
- **Box check `box-type-v2-real`**: the v1 recipe, plus crops from the same S1-S4 photos (train) and S5 photos (val). Accuracy on ground-truth crops, median of 3 seeds: real 35 went from 0.91 to 0.94, scenes from 0.90 to 0.94.

# Test sets

| Split | Photos | Items | Role |
|---|---|---|---|
| real_val | 16 | 16 | selection (real one-item) |
| multi_val | 76 | 317 | selection (synthetic scenes) |
| real_multi_val | 12 | 73 | selection (real multi-item, layout S5) — new |
| real_single | 42 | 42 | test: real 35 plus 7 one-item photos of products not in training |
| real_multi | 24 | 115 | test: real multi-item photos, 3-7 items each |
| synth_single / synth_multi | 42 / 24 | 42 / 115 | test: synthetic twins matched to the two real sets |

# Results

One detector call at confidence 0.30. Each cell is the median of 3 paired seeds, with the range in brackets. "Either" means the item was boxed at IoU 0.5 with either class.

| Recipe | real_single F1 | real_multi F1 | real_multi either | real_multi wrong class | synth_multi F1 | real_multi_val F1 |
|---|---|---|---|---|---|---|
| negatives (deployed recipe), no check | **0.91** (0.72-0.94) | 0.32 (0.23-0.32) | 0.21 | 3 | 0.37 | 0.25 |
| mix25-neg, check v1 (previous pick) | 0.80 (0.80-0.80) | 0.44 (0.42-0.45) | 0.38 | 6 | 0.87 | 0.34 |
| mix25-neg, check v2 | 0.82 (0.78-0.84) | 0.48 (0.44-0.52) | 0.38 | 3 | 0.92 | 0.36 |
| **mix25-neg-real, no check** | 0.71 (0.68-0.76) | **0.75** (0.73-0.77) | **0.83** | 8 | 0.80 | 0.86 |
| mix25-neg-real, check v1 | 0.80 (0.80-0.83) | 0.68 (0.66-0.72) | 0.83 | 18 | 0.88 | 0.80 |
| **mix25-neg-real, check v2** | 0.84 (0.81-0.85) | 0.74 (0.74-0.77) | **0.83** | 10 | **0.94** | **0.86** |

- **The 48 real photos matter far more than anything else tried so far.** On real multi-item photos, F1 goes from 0.48 to 0.74-0.75 and either-class recall from 0.38 to 0.83. Every earlier recipe trained on synthetic scenes alone stayed below 0.5 there, even with 0.9+ on synthetic scenes. Synthetic F1 was not a good stand-in for real multi-item F1.
- Picked on val by median F1: `mix25-neg-real + box-type-v2-real` on both multi_val and real_multi_val. On real_val the pick is still `negatives + none`.
- Check v1 hurts the new detector on real multi-item photos (F1 0.75 to 0.68; wrong class 8 to 18). Check v2, which saw real multi-item crops, does not hurt (0.74). It gains on single photos (0.71 to 0.84) and on synthetic scenes.
- For one run (mix25-neg-real s3002 + check v2 s3002), the image-bootstrap 95% intervals on F1 are 0.66-0.82 for real_multi and 0.76-0.93 for real_single.

## Where the new pipeline still loses

- **One-item photos: extra boxes, not misses.** On real_single, either-class recall is 1.00 (0.95-1.00), but precision is 0.78-0.80, from 9-11 extra boxes on 42 photos. The deployed recipe has 2-3. Training on multi-item photos teaches the detector to return several boxes per photo.
- **Multi-item photos: class mix-ups and misses in piles.** 0.83 of items are boxed but only 0.74 with the right class: 7-11 of 115 items get the wrong class. Check v2 does not reduce this on real photos (10, against 8 with no check). 17% of items are still not boxed at all.
- **Empty frames (one call, conf 0.30, 133 held-out frames).** The new detector boxes 49-67 frames with no check, and the deployed model boxes 0. The check's "other" drop cuts this to 2-46, but how much it removes depends mostly on the check seed: seed 3002 leaves 2-10, while seeds 3001 and 3003 leave 15-46. The full scanner was not rerun.
- Seeds still matter: on real_single, the deployed recipe spans 0.72-0.94.

# Larger detector: yolo26s (`mix25-neg-real-26s`)

The same data and recipe as `mix25-neg-real`, but starting from Ultralytics' COCO-pretrained yolo26s.pt: 10.0M parameters, against about 2.4M for nano. The nano runs start from pilot50, which is COCO yolo26n fine-tuned on 30 photos, so the starting points differ slightly. Seeds 3001-3003, all 50 epochs, about 36 min each with three running in parallel on the 4090. Output: runs/detect/mix25negreal-s-seed300{1,2,3}/ and runs/detect/balanced-retrain-26s-2026-11-06.json.

| Recipe | real_single F1 | real_single extra boxes | real_multi F1 | real_multi either | real_multi wrong class | synth_multi F1 | real_multi_val F1 | Empty frames boxed (paired check seed) |
|---|---|---|---|---|---|---|---|---|
| nano, no check | 0.71 (0.68-0.76) | 18 | 0.75 (0.73-0.77) | 0.83 | 8 | 0.80 | 0.86 | 49 / 67 / 60 |
| nano, check v2 | 0.84 (0.81-0.85) | 11 | 0.74 (0.74-0.77) | 0.83 | 10 | 0.94 | 0.86 | 31 / 10 / 16 |
| small, no check | 0.83 (0.72-0.84) | 11 | **0.78** (0.74-0.79) | **0.85** | **5** | 0.83 | 0.85 | 58 / 71 / 40 |
| **small, check v2** | **0.87** (0.82-0.90) | **7** | 0.77 (0.76-0.77) | **0.85** | 10 | 0.94 | 0.86 | **16 / 9 / 7** |
| deployed recipe, no check | 0.91 (0.72-0.94) | 2 | 0.32 | 0.21 | 3 | 0.37 | 0.25 | 0 / 0 / 27 |

- **Small is a little better everywhere, but not by much.**
  - real_single F1: +0.03, with 4 fewer extra boxes.
  - real_multi F1: +0.03, with 2 more items found, out of 115.
  - Empty-frame boxes with the check: about half as many.
  - Each of these is about the size of the run-to-run intervals (real_multi bootstrap ±0.08), so it is a direction, not a proven gain.
- On val, the selection rule (median F1) does not separate the two sizes. real_multi_val is 0.86 for both, and the multi_val pick (small + check v1) is not better on test. A larger real val set is needed to choose between them.
- **The size does not fix the main errors.**
  - With the check, about 10 of 115 multi-item items still get the wrong class.
  - About 15% of items are still not boxed.
  - On one-item photos it still trails the deployed recipe: 0.87 against 0.91.
  - Without the check, the small detector has fewer class mix-ups (5). The check v2 then adds 5, so on real multi-item photos the check is now the weaker class source.
- **Cost.**
  - CPU time per call at 640 px, 2 threads, PyTorch, including preprocessing: nano 48 ms, small 72 ms.
  - With one call per photo, that is +25 ms. With the scanner's ~48 extra views, about +1.2 s per photo.
  - The ONNX timing was not measured.
  - The weights are 19.4 MB against 5.1 MB.
- **Verdict.** Use small if one call per photo is the plan, since the cost is small. Under the full multi-view scanner it is not worth it yet. More data (suggestion 1) and a check trained on detector boxes (suggestion 3) target the remaining errors more directly. A bigger model (yolo26m) is unlikely to help more than small did.

# Box check trained on detector boxes (`box-type-v3-detboxes`)

v2's crops, plus crops cut at the boxes that detectors return at confidence 0.1 or above on train photos. A box takes an item's class at IoU 0.5 or more with that item. It becomes "other" when its IoU is below 0.3 with every item, and is skipped in between (`label_detector_boxes` in train_box_type.py). To get realistic mistakes, each set uses detectors that were not trained on its photos:

- **Real multi-item S1-S4:** `mix25-neg` s3001-3003, 548 crops.
- **container-multi-v1 train:** `negatives` s3001-3003, 12,124 crops. These detectors never saw the scenes, but they did see the set's real photos.

Train has 784 "other" crops, against 148 in v2. Accuracy on ground-truth crops, median of 3 seeds: real 35 went from 0.94 to 1.00 and scenes from 0.94 to 0.95. Output: runs/box_type/box-type-v3-detboxes/ and runs/detect/balanced-check-v3-2026-11-06.json.

| Detector + check | real_single F1 | real_single extra boxes | real_multi F1 | real_multi wrong class | synth_multi F1 | Empty frames boxed (paired seeds) |
|---|---|---|---|---|---|---|
| negatives, none | 0.91 (0.72-0.94) | 2 | 0.32 | 3 | 0.37 | 0 / 0 / 27 |
| negatives, v2 | 0.88 (0.72-0.94) | 3 | 0.29 | 2 | 0.44 | 0 / 0 / 9 |
| **negatives, v3** | **0.95** (0.80-0.96) | **0** | 0.30 | 2 | 0.45 | **0 / 0 / 0** |
| nano real, v2 | 0.84 | 11 | 0.74 | 10 | 0.94 | 31 / 10 / 16 |
| nano real, v3 | 0.89 | 7 | 0.72 | 13 | 0.96 | 38 / 0 / 58 |
| small real, none | 0.83 | 11 | **0.78** | **5** | 0.83 | 58 / 71 / 40 |
| small real, v2 | 0.87 | 7 | 0.77 | 10 | 0.94 | 16 / 9 / 7 |
| small real, v3 | 0.91 | 5 | 0.74 | 13 | 0.95 | 8 / 0 / 28 |

- **One-item photos: v3 is the best check with every detector.**
  - With the deployed detector (negatives s3002), check seeds 3002 and 3003 reach F1 0.96, with no extra box, no wrong class and no empty-frame box. Without a check it scores 0.94 (1 extra box, 1 wrong class).
  - That is 2 items of 42, inside the interval (0.92-1.00 against 0.87-0.99), so it is a likely gain, not a proven one. It costs nothing measured.
  - real_val stays at 1.00.
- **Multi-item photos: v3 is worse.** It turns bottles in piles into cans. For small s3002 + v3 s3002 on real_multi, correct bottles fall from 46 to 35 and false cans rise from 11 to 19. Its detector-box crops are about 96% from synthetic scenes; only 548 come from real piles.
- On real multi-item photos, every check so far adds class mix-ups. The small detector alone has the fewest (5).
- **Empty frames still depend on the check seed** (0 to 72 frames). Seed 3002 is best for v1, v2 and v3 alike, so averaging seeds (suggestion 4) still applies.

# Pre-deployment checks: the full app scanner

The scores above come from one detector call at imgsz 640. The app does more:
- **Single mode:** one call, plus a face filter.
- **Bulk mode:** a full-frame call at imgsz 960, 38 discovery views, a native-crop recheck, and a 0.30 display floor.

So every candidate was run through `UltralyticsDetector.predict` itself, on these sets:
- real_single and real_multi
- the 207 held-out empty frames

"No views" means bulk mode with the 38 discovery views turned off, so only the full frame and the recheck remain.

Raw output is in `runs/detect/full-scanner-check-2026-11-06.json`; the driver script was a scratch file. The yolo26s rows show the median of 3 seeds, with the range in brackets.

| Detector | Mode | real_single F1 | real_multi F1 | Empty frames boxed |
|---|---|---|---|---|
| deployed (negatives s3002) | single | 0.94 | 0.33 | 20 |
| deployed | bulk, all views (live today) | 0.92 | 0.51 | 24 |
| deployed | bulk, no views | 0.92 | 0.42 | 0 |
| **deployed + check v3 s3002** | **single** | **0.96** | 0.33 | **0** |
| deployed + check v3 | bulk, all views | 0.88 | 0.47 | 0 |
| yolo26s `mix25-neg-real` | single | 0.83 (0.69-0.84) | 0.64 (0.64-0.66) | 40 (4-95) |
| yolo26s | bulk, all views | 0.79 (0.65-0.84) | 0.65 (0.65-0.65) | 36 (22-83) |
| **yolo26s** | **bulk, no views** | 0.86 (0.61-0.89) | **0.72 (0.71-0.75)** | **4 (1-5)** |

**ONNX on 2 CPU threads** (median seconds per photo, real_multi; real_single in brackets):

| Pipeline | Single | Bulk, all views | Bulk, no views |
|---|---|---|---|
| deployed | 0.74 (0.60) | 2.30 (2.24) | 0.59 (0.55) |
| deployed + check v3 (check in PyTorch) | 0.76 (0.62) | 2.37 (2.40) | 0.63 (0.61) |
| yolo26s | 0.81 (0.59) | 4.38 (4.11) | 0.79 (0.67) |

These timings were measured on this PC. `cloud-deployment.md` gives about 5 s for today's bulk scan on the Space, against 2.3 s here, so expect Space times to be about 2x these.

What the checks show:

1. **Single mode: deployed detector + check v3 holds up in the full scanner.** It scores 0.96 against 0.94 without the check, with 0 extra boxes, 0 wrong class and 0 of 207 empty frames boxed (20 without the check). The check adds about 0.02 s per photo on CPU.
2. **Bulk mode: yolo26s with no discovery views beats today's bulk scan on multi-item photos**, 0.72 against 0.51. It also boxes fewer empty frames (4 against 24) and is about 3x faster (0.8 s against 2.3 s). With yolo26s, the 38 views add extra boxes (52-65 on real_multi) without improving F1. Turning them off is the better setting.
3. **The full scanner scores lower than the one-call test.** yolo26s scores 0.72 here against 0.78 in one call. Bulk mode runs at imgsz 960 while training used 640, and applies the 0.30 floor.
4. **The yolo26s seeds disagree on one-item photos in bulk mode.** Seed 3002 scores 0.61 there, with 14 wrong class, while 3001 and 3003 score 0.86-0.89. The one-call val split did not show this; seed 3002 had the best real_val score. A seed should be picked by running the val splits through the full scanner, never by these test numbers.
5. **Wired into the app** (same day, after these checks):
   - The manifest gains two roles:
     - `container_bulk`: yolo26s seed 3003, the best seed on real_multi_val. Seeds were picked on val only.
     - `box_type`: check v3 seed 3002.
   - `detector_app` routes requests like this:
     - Single mode uses the deployed detector + the check.
     - Bulk still photos go to `container_bulk` with `still_views=False` and no check.
     - Live frames, including the periodic recover call, stay on the deployed detector with their views. Live mode was not part of this study, and keeping one model per live session keeps the tracks consistent.
   - The check runs only in single mode, whichever detector is used.
   - `deploy_hf_space.py` stages the check without an ONNX copy, since it runs in the Space's CPU PyTorch.
   - `export_onnx.py` now also exports `container_bulk`.
6. **Second room: not tested.** All real test photos come from one person, one room and one day. This still needs new photos.

# What to run now

| Mode | Pipeline | Full-scanner real test F1 |
|---|---|---|
| Single item | deployed detector (negatives s3002) + check v3 s3002 | 0.96 (one-item), 0 of 207 empty frames boxed |
| Bulk / multi-item | yolo26s `mix25-neg-real`, no check, discovery views off | 0.72 (multi-item, median of 3 seeds), against 0.51 today |

Both still need a second room before deployment (caveats below). The single-mode pair is the cheaper change, since it keeps the deployed detector.

# Caveats

- The real multi-item train and test photos were taken by one person on one day (2026-11-05), probably with the same products and room; only the layouts differ. 0.75 is likely optimistic for a new room or new products.
- real_multi has 24 photos and 115 items, so one item is about 0.9 points of recall. The real_single interval is wide (0.76-0.93).
- The deployed recipe's `tuned_conf` comes out at 0.05: tuning on all three val splits is dominated by the multi-item splits, where that model returns too few boxes. Scores at 0.30 are the ones to compare.
- No deployment change was made. The new pipeline does not beat the deployed one on one-item photos (0.84 against 0.91) or on empty frames.

# Suggestions, in order of expected gain

1. **Collect more real multi-item photos, from other rooms and people.** 48 photos added +0.27 F1, the biggest jump in the project. Aim for about 100-200 more, including piles, touching items and lying cans. Keep one session from a different room as a test, so the result is not judged on the same day and room.
2. **Use one model per mode, or a mode-aware threshold.** The deployed model is best on one-item photos and the new one on multi-item photos. Cheapest option: keep both, and route by the app's single/bulk mode. Alternatively, tune a separate confidence for each mode on real_val and real_multi_val.
3. **Box check on detector boxes: done (v3).** It helps one-item photos and hurts piles (section above). Next: give real-pile detector crops more weight, or more of them (from more real multi-item photos), and try a smaller crop margin in piles, since neighbouring items may sway the class. Until then, skip the check in bulk mode.
4. **Average the 3 check seeds instead of using one.** The "other" drop on empty frames ranges from 2 to 46 boxes by check seed. Averaging the probabilities of the 3 seeds (about 5 ms per box each) should remove most of that luck. Set the "other" threshold on val empty frames from a room that is not in the test set.
5. **Larger input size for multi-item photos.** yolo26s was tried (section above): +0.03 F1, a modest gain. Still untried: imgsz 960 (compare_detection_resolution.py exists), 3 seeds, since 15% of items in multi-item photos are never boxed.
6. **Weight the real photos more heavily.** They are 7% of train images. Try 6x repetition, or a short fine-tune on real photos only after the mixed run. This is cheap: about 30 min for 3 seeds in parallel.
7. **Mine hard negatives from other empty rooms.** Add frames from new rooms (not clips 2 and 5) where the detector fires, to train as empty images. This targets the 49-67 empty-frame boxes without touching the holdout.
8. **Look at the 9-11 extra boxes on real_single before changing anything.** If they are duplicates (a label or cap boxed separately from the whole bottle), a containment merge after NMS fixes them for free. If they are background, item 7 applies.
