# Per-box can/bottle check, empty-frame boxes and the scanner's extra views (2026-11-06)

Follows the recommended next steps in detection-metrics-2026-11-05.md (items 1-4 and 6 there).

Code: src/bcrs_vision/box_type.py, scripts/train_box_type.py, scripts/evaluate_detection_metrics.py (`--box-type`), scripts/scanner_view_study.py, scripts/draft_multi_item_labels.py, and the `box_type` / `second_view` options of `UltralyticsDetector` in detector_app.py. Both options are off by default; the deployed scanner is unchanged.

Outputs (gitignored): runs/box_type/box-type-v1/seed300{1,2,3}/, runs/detect/box-type-pipeline.json, runs/detect/scanner-view-study-{deployed,mix25neg}.json.

# 1. Per-box can/bottle check

- Training crops are ground-truth boxes with random jitter, not boxes the detector produced.
- Model: the close-up MobileNetV3 bottle/can/other classifier (closeup-v3-webcam) fine-tuned on letterboxed detector-style crops (10% pad, jitter) from container-multi-v1 train. Slim cans (long/short side at least 2.2) are sampled 3x, since only 59 of 523 real train cans are slim against a test median aspect of 2.5. Three seeds (3001-3003); temperature set on val.
- In the pipeline, the detector runs once and the check then looks at every box. A box takes the check's class when bottle or can reaches 0.5. Two same-class boxes at IoU 0.7 or more then merge. A box whose "other" score reaches 0.5 is dropped (see section 2).
- Ground-truth crops: val accuracy 0.96-0.99. Real 35: 0.91-0.94. Scenes: 0.90-0.91. Bottle recall is the weak side (real 35: 0.82-0.88).

One detector call, confidence 0.30. Each cell is the median of 3 paired runs: detector seed k with check seed k, for k in 3001-3003. The range is in brackets. All 9 pairings are in the JSON. F1 and either-class recall (item boxed at IoU 0.5 with any class):

| Detector recipe | Check | Real 35 F1 | Real 35 either-class recall | Real 35 mAP50 | Scenes F1 | Scenes either-class recall | Scenes mAP50 | Scenes wrong class |
|---|---|---|---|---|---|---|---|---|
| negatives | none | 0.94 (0.74-0.97) | 0.97 (0.89-1.00) | 0.97 (0.93-0.97) | 0.32 (0.26-0.34) | 0.25 (0.21-0.31) | 0.27 (0.22-0.27) | 33 (33-65) |
| negatives | box check | 0.91 (0.68-0.93) | 0.97 (0.89-1.00) | 0.86 (0.79-0.89) | 0.37 (0.31-0.43) | 0.25 (0.21-0.31) | 0.31 (0.25-0.34) | 12 (10-22) |
| mix25 | none | 0.79 (0.77-0.79) | 0.97 (0.97-0.97) | 0.84 (0.83-0.85) | 0.69 (0.66-0.72) | 0.98 (0.98-0.99) | 0.63 (0.57-0.69) | 175 (141-189) |
| mix25 | box check | 0.84 (0.83-0.87) | 0.97 (0.97-0.97) | 0.84 (0.79-0.85) | 0.89 (0.89-0.90) | 0.98 (0.98-0.99) | 0.84 (0.83-0.84) | 67 (62-69) |
| mix25-neg | none | 0.73 (0.72-0.82) | 0.97 (0.97-1.00) | 0.81 (0.79-0.88) | 0.69 (0.69-0.71) | 0.98 (0.98-0.98) | 0.63 (0.62-0.67) | 161 (146-166) |
| mix25-neg | box check | 0.85 (0.84-0.85) | 0.97 (0.97-1.00) | 0.89 (0.83-0.89) | 0.89 (0.88-0.90) | 0.98 (0.98-0.98) | 0.84 (0.83-0.85) | 64 (60-74) |

For one run (mix25 s3001 + check), the 95% intervals on the real 35 are: F1 0.77-0.96 (image bootstrap), recall 0.74-0.95 (Wilson) and either-class recall 0.85-0.99 (Wilson). One run's interval is wider than the spread across seeds.

- Target 1 (scenes F1 at least 0.85, one call) is met by every scene-trained detector with the check: median 0.89.
- Target 2 (real 35 F1 at least 0.97) is not met. With the check, the scene-trained detectors reach 0.84-0.85, up from 0.73-0.79 without it. The deployed recipe (negatives) drops from 0.94 to 0.91.
- The check hurts on real photos for one reason. All three of its real-35 errors on the deployed scanner are close-up shots of opaque, fully labelled Pokka tea bottles (C04-NEXT-031, -036, -037), where no cap or shoulder is visible. The check calls them cans at 0.57-1.0. The detector had all three right.
- Picked on val by median multi_val F1 (val shares rooms with test): mix25 + box check.

# 2. Empty-frame false boxes in the scanner

The full bulk scanner was run with diagnostics on the 133 held-out empty frames (clip 2 person, clip 5 dim room). The 27 older frames in the earlier count of 160 were not found, so compare_detection_resolution.py was not rerun on 160. Each displayed box was traced to the model call that made it.

- Deployed model: 16 boxes on 15 frames. 13 of the 16 boxes came from quarter-turned strips of the lower half of the frame (views 38, 42, 43, 46 of 48 at 1920x1080), 2 from a native tile (view 13) and 1 from a refine crop. None came from the full frame. 13 of the 16 were seen by one view only.
- What they are: the red gaming chair boxed as a can (0.37-0.81) and wide head-and-shoulders regions boxed as a bottle (0.31-0.39). 14 of the 16 are in the clip 2 room.
- Retrain (mix25-neg seed 3001): 34 boxes on 32 frames, mostly views 47, 1 and 44. 18 had one view, 14 had two.

Rules replayed offline on the same scanner output (deployed model, detector class):

| Rule | Empty frames with a box | Empty boxes | Real 35 correct | Scene items correct |
|---|---|---|---|---|
| none | 15 | 16 | 35 | 500 |
| a crop-only box needs 2 views or conf at least 0.6 | 6 | 7 | 35 | 495 |
| 2 views or conf at least 0.7 | 4 | 4 | 35 | 482 |
| 3 views or conf at least 0.6 | 5 | 5 | 35 | 492 |
| box check, drop "other" at least 0.5 | 1 | 1 | 32 | 551 |
| box check + 3 views or conf at least 0.6 | 0 | 0 | 32 | 540 |

- The second-view rule (`second_view=True`) removes about half the boxes and costs 5-18 scene items. The high-scoring chair "cans" pass it.
- The box check's "other" score separates them much better. 15 of the 16 empty-frame boxes score 0.78-1.0 "other". No real-35 box and 3 of 631 scene boxes reach 0.5, and those 3 were extra boxes, not found items. On the retrain it takes empty boxes from 34 to 1.
- Caveat: the check's "other" crops come from container-multi-v1 train backgrounds, which include frames from the same rooms as this holdout. A clip from a different room is needed before trusting the 16-to-1 drop.
- The table above is read on the test splits. The rules were compared again on val (runs/detect/scanner-view-study-deployed-val.json; real val 16 items, multi val 317) and rank the same way:
  - No rule: 201 scene items correct, 83 extra boxes.
  - Box check with the "other" drop: 275 correct, 8 extra. Real val stays 16 of 16. Empty boxes fall from 16 to 1.
  - Second-view rules (detector class): 197-200 correct. They lose 1-4 items for 7 down to 4 empty boxes.
- The second-view default (2 views, or confidence 0.6) was set before this study. It was not tuned on either split.
- Recommendation: use the box check's "other" drop rather than the second-view rule. The rule was later removed from `detector_app.py` and from this study's script (balanced-retrain-2026-11-06.md); the numbers above come from the version that had it.

# 3. Does the scanner still need the extra views?

The same scanner was run with the discovery views removed (full frame plus native-crop refine). Time is wall-clock per photo on an RTX 4090, measured once per mode. The hosted CPU time was not measured; the 2026-11-05 note puts the saving there at about 2.5 s per photo.

| Detector | Views | Real 35 correct | Scene items correct (either class) | Scene extra boxes | Empty frames boxed | s/photo (scenes) |
|---|---|---|---|---|---|---|
| deployed (negatives s3002) | all | 35 | 500 (612) | 131 | 15 | 0.72 |
| deployed | none | 34 | 298 (340) | 47 | 0 | 0.13 |
| mix25-neg s3001 + check | all | 31 | 646 (717) | 96 | 1 | 0.91 |
| mix25-neg s3001 + check | none | 31 | 643 (708) | 69 | 0 | 0.12 |

- With the deployed model, the extra views matter. They are where 202 of its 500 correct scene items come from.
- With a scene-trained detector and the check, they add 3 correct items and 9 either-class finds, cost 27 extra boxes and 1 empty-frame box, and take about 7x the time.
- So the views can be dropped once a scene-trained detector replaces the deployed one. The precondition does not hold yet: that detector gets 31-32 of the real 35 right, against 35 for the deployed scanner.

# 4. Seed medians and intervals

- evaluate_detection_metrics.py now reports, per split: Wilson 95% intervals on recall and either-class recall, an image-level bootstrap interval on F1, all-point AP50, and a confidence threshold tuned on val. The seed table gives the median, min and max over 3 seeds, and recipes are picked by median val F1, never by the best seed.
- Seed spread stays large on the real 35 for the negatives recipe (F1 0.74-0.97 without the check). With the check, the spread narrows for the scene-trained recipes (real 35: 0.83-0.87; scenes: 0.88-0.90).

# 5. Teammate's multi-item photos

- 84 photos: 60 train (20 layouts, S1-A to S5-D, 3 shots each) and 24 test (F1, F2, T1, T2, 6 each). Grounding DINO draft boxes were made for all of them: data/annotations/multi-item-2026-11-05-draft/, 508 boxes, 15 with a guessed class. review.json lists the guessed lines.
- They are not used for training or scoring yet. Drafts get classes wrong in piles (for example F1-6) and miss touching items, so every box needs a human check in a YOLO labelling tool first. The repo workbench labels one box per image.

# Data still needed

- Correct the 84 draft label files. The 24 test photos then become the first real multi-item test set, the one the 2026-11-05 note asked for.
- More close-ups of opaque, fully labelled bottles (Pokka-style tea), at the framing of the real 35. This is now the check's main error.
- More slim 325 ml cans, standing and lying, alone and among bottles.
- Empty clips from other rooms and people. 14 of the 16 deployed empty-frame boxes come from one room (gaming chair), and the "other" crops share that room.

# Limits

- The real test set is 35 items; one item is about 3 points of recall.
- The scenes are synthetic and reuse 35 items.
- The scanner study uses one check seed (3001) and one retrain (mix25-neg s3001).
- Timing was measured on a GPU shared with nothing else, but only once per mode.
