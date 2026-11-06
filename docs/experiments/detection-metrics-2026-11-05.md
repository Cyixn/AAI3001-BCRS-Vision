# Extended detection metrics for the container detector (2026-11-05)

Scripts: scripts/evaluate_detection_metrics.py (tests: tests/test_detection_metrics.py) and scripts/build_detection_metrics_report.py. Outputs: runs/detect/detection-metrics.json, runs/detect/detection-metrics-agnostic-nms.json and docs/experiments/detection-metrics-2026-11-05.pdf. Metric definitions and Ultralytics behaviour, with sources: docs/detection-metrics-reference.md.

# What was measured

- Nine existing YOLO26n weights, no retraining: the deployed model (negatives seed 3002), its two sibling seeds, the three mix25-neg seeds, mix25 seed 3001, multi seed 3003 and the pilot50 starting point.
- Three test sets: the 35 real test photos (one item each), the 150 synthetic multi-item scenes (732 items), and 133 held-out no-container frames (clip 2 person, clip 5 dim room).
- One plain predict call per image at 640 px. This measures the model, not the hosted scanner, which adds 38 extra views, merging and a face filter. Scanner numbers are in container-multi-scenes-2026-11-03.md.
- Counts at confidence 0.30 (the hosted display threshold). A box is a true positive (TP) if it has the right class and IoU of at least 0.5 with an unmatched item, most confident box first. Unmatched boxes are false positives (FP); unmatched items are false negatives (FN).
- Precision, recall, F1. Mean IoU and box Dice (2 IoU / (1 + IoU)) over matched boxes. Dice loss = 1 - F1 over the counts. Tversky loss = 1 - TP / (TP + 0.3 FP + 0.7 FN), which punishes misses more than false boxes (Salehi et al. 2017). mAP50 and mAP50-95 from Ultralytics val.
- NMS: the app's default (NMS at IoU 0.7 on YOLO26's one-to-many head), NMS at IoU 0.5, the NMS-free one-to-one head (nms=False), and class-agnostic NMS.
- Ultralytics val reports P, R and F1 at the confidence where mean F1 peaks, not at 0.30, so its P/R differ from our counts. The PDF shows both.

# Check

The deployed model's single call on the multi-item scenes gives 150 TP and 64 FP, matching the 150 found and 64 false boxes in the 2026-11-03 record. Its Ultralytics val numbers also match (mAP50 0.392, mAP50-95 0.314).

A first run was wrong and was discarded: in Ultralytics 8.4.160, once a YOLO object has been called with nms=False, later default calls on it keep the NMS-free head. The script now uses one model object per mode. The app never passes nms=False, so it is not affected.

# Results

- Deployed model, real 35 photos: TP 34, FP 1, FN 1, F1 0.971, mean IoU 0.907, box Dice 0.950, Tversky loss 0.029, mAP50 0.984, mAP50-95 0.815. Its one miss (a can) is boxed but called a bottle.
- Deployed model, multi-item scenes: TP 150, FP 64, FN 582, recall 0.205, F1 0.317, Tversky loss 0.740, mAP50-95 0.314. One call returns too few boxes. The scanner's extra views lift this to recall 0.70.
- Retrains with synthetic scenes, multi-item scenes: F1 0.69-0.74, recall 0.76-0.79, mAP50-95 0.69-0.78, Tversky loss 0.24-0.29. On the real 35 photos, the same models fall to F1 0.68-0.82 and mAP50-95 0.57-0.77, against the deployed model's 0.971 and 0.815.
- Seed spread is as large as the recipe effect. The deployed model's sibling seeds score F1 0.971, 0.943 and 0.738 on the real 35 photos, with the same data and recipe.

# Finding 1: boxes are good; class labels are the problem

- Localisation is strong for every fine-tuned model. Matched boxes have mean IoU 0.86-0.96 and box Dice 0.92-0.98, and mAP50-95 is 70-95% of mAP50 (mostly over 80%), so boxes stay tight at strict IoU.
- Class-agnostic recall (an item boxed at IoU 0.5 or more, with either class) is 97-100% on the real 35 photos and 98-99% on the multi-item scenes for every retrain.
- Most misses are wrong-class boxes: 80-100% of FN on the real photos and 91-97% on the multi-item scenes, for the retrains.
- Almost every false box is a box of the other class on a real item. For mix25-neg seed 3001 on the multi-item scenes, 294 of 304 FP sit on an item at IoU 0.5 or more with the wrong class, and only 7 are on background. NMS runs per class, so about half of those are items that keep both a bottle box and a can box.
- So once a model is trained on multi-item scenes, it finds almost everything. What remains is telling cans from bottles, the same slim-can problem found in the 2026-11-03 note.

# Finding 2: NMS settings are not the lever

- NMS IoU 0.5 against 0.7: mAP50-95 changes by 0.003 or less, and FP by 0 to 6.
- NMS-free head: 5-31% fewer FP on the multi-item scenes, but mAP50-95 there drops 0.015-0.04 and F1 drops 0.00-0.04. On the real photos it helps two models (F1 0.738 to 0.795, 0.789 to 0.817) and hurts five. The pilot50 model's one-to-one head returns no boxes at 0.30. Keep the app's NMS path.
- Class-agnostic NMS removes 48-98 FP per retrain on the multi-item scenes, but loses 43-60 TP because the wrong class often has the higher score. F1 changes by -0.02 to +0.004 on the scenes and -0.07 to +0.03 on the real photos (best: mix25-neg seed 3003, 0.821 to 0.853).

# Finding 3: empty-frame false boxes come from the scanner, not the model

- At confidence 0.30, a single call boxes 0 of 133 held-out empty frames for 8 of 9 models (mix25 seed 3001: 1). At 0.10, the worst fine-tuned model boxes 3.
- With the full scanner, the retrains boxed 3-143 of 160 empty frames, and the deployed model 22 (2026-11-03 note). Those false boxes therefore come from the scanner's crops, tiles and rotations, which see small regions at higher zoom.
- Retraining with more empty frames (mix25-neg) targeted the model. It should target the scanner's extra views instead.

# Finding 4: the real test set is too small to rank models

- With 35 items, one item is about 3 points of recall. The 95% Wilson interval for the deployed model's 34/35 is 0.85-0.99; for mix25-neg seed 3003's 32/35 it is 0.78-0.97. They overlap.
- The best confidence threshold differs by model and test set (deployed: 0.05 on both; mix25-neg seed 3003: 0.75 on real photos, 0.35 on scenes). The single 0.30 threshold is not tuned for the retrains.

# Recommended next steps

- 1. Add a can/bottle check on each detected box. Run the detector as the box finder and decide the class with a crop classifier. The repo already has a MobileNetV3 bottle/can/other classifier (closeup_type.py) for close-ups; fine-tune it on detector crops (real train boxes plus pasted scene boxes, more slim cans) and test it on the 35 real photos and the scenes. Since class-agnostic recall is already 98-99%, this targets most of the remaining error in a retrained model. Success: F1 on the real 35 photos of at least 0.97 and on scenes of at least 0.85, using one detector call.
- 2. Collect the real data already planned: about 20 real multi-item photos for a held-out test, more slim 325 ml cans, and no-container clips in other rooms. Without them, the real test cannot separate models (finding 4), and scene results stay synthetic.
- 3. Fix empty-frame false boxes in the scanner, not in training. Log which stage (crop, tile, rotation) makes each empty-frame box with the existing diagnostics option, then require a crop-only box to be confirmed by a second view or a higher threshold. Re-score with compare_detection_resolution.py on the 160 empty frames.
- 4. Choose models by the median of 3 seeds, with confidence intervals, and tune the threshold on val (note that val shares rooms with test). Report class-agnostic recall and the wrong-class count next to mAP so class errors and localisation errors stay separate.
- 5. Keep NMS as it is (one-to-many head, IoU 0.7). Do not switch to NMS-free or class-agnostic NMS; neither raised F1.
- 6. Once a model keeps the real 35 photos and multi-item recall near 0.79 from one call, test whether the scanner still needs all 38 extra views. Dropping them would cut about 2.5 s per photo and most empty-frame false boxes.

# Limits

- Single call at 640 px only; hosted scanner behaviour differs (see the 2026-11-03 note).
- The multi-item scenes are synthetic and reuse 35 items about 21 times each.
- Dice and Tversky here are computed from detection counts and box overlap; the detector is not trained with these losses.
- Class-agnostic recall counts an item as found if any box of the other class overlaps it at IoU 0.5 or more.
