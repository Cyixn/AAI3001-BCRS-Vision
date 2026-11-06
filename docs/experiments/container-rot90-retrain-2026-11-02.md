# Experiment record: training the container detector on 90°/270° copies

## Identity

- Experiment ID: container-rot90-retrain
- Date: 2026-11-02
- Objective or hypothesis: The deployed detector (`drive-v2-negatives-seed3002`)
  was trained with `degrees: 0`, so sideways containers are found only because
  the scanner adds 90°/270° turned views. Training on exact 90°/270° copies
  should make one plain model call find sideways containers, which could later
  let the scanner drop the turned views and run faster.

## Method

- Data: `container-drive-v2-rot90`, built by
  `scripts/build_container_rot90_dataset.py`. The train split gets exact 90° and
  270° copies (3513 images). Val (16) and test (35) are unchanged.
- Recipe: identical to the deployed model (start from
  `pilot50-yolo26n-seed3001/weights/best.pt`, 50 epochs, patience 15, batch 8,
  imgsz 640, 4 workers), seeds 3001, 3002 and 3003. Seeds 3002 and 3003 used
  `--cache ram --workers 8`; this did not change epoch time (about 35 s).
- Comparison: the three `drive-v2-negatives` seeds (deployed = seed 3002).
- Scoring (scratch script, `.pt` weights on GPU): the 35 test images turned 0°,
  90° and 270°, long edge capped at 2560 px.
  - raw = one model call at 640 px, conf 0.30.
  - still = the full scanner bulk pipeline with its turned and tiled views.
  - A box counts when it overlaps a ground-truth box at IoU ≥ 0.5 with the
    right class. `+n` = displayed boxes matching no ground truth.
  - No-container frames: frames where the full pipeline shows any box
    (clip2-person 87, clip5-dim-room 46, older faces 27).

## Results

| Model | raw 0° | raw 90° | raw 270° | still 0° | still 90° | still 270° | person | dim room | faces |
|---|---|---|---|---|---|---|---|---|---|
| negatives 3001 | 33 +1 | 26 +11 | 25 +8 | 33 +7 | 32 +8 | 33 +5 | 19 | 12 | 22 |
| **negatives 3002 (deployed)** | **34 +0** | 28 +11 | 26 +7 | **35 +5** | **34 +7** | **34 +6** | 13 | 2 | 7 |
| negatives 3003 | 31 +17 | 20 +19 | 21 +24 | 33 +36 | 34 +24 | 33 +28 | 84 | 2 | 27 |
| rot90 3001 | 30 +4 | 30 +7 | 29 +5 | 32 +3 | 32 +4 | 33 +4 | 2 | 0 | 0 |
| rot90 3002 | 22 +4 | 25 +7 | 26 +5 | 31 +15 | 26 +16 | 25 +14 | 20 | 20 | 27 |
| rot90 3003 | 26 +2 | 27 +4 | 26 +4 | 31 +4 | 30 +3 | 30 +5 | 2 | 8 | 3 |

Containers found out of 35; empty-frame columns are frames with any box.

Ultralytics test metrics of the rot90 runs (mAP50 / recall): seed 3001
0.969 / 0.936 (39 epochs), seed 3002 0.891 / 0.833 (early stop at 26),
seed 3003 0.931 / 0.909 (50 epochs).

## Decision

- Keep the deployed model. On the full scanner pipeline, which is what users
  get, it finds 35/34/34 of 35 upright/90°/270°; no rot90 seed matches that.
- Rotated training helps a single sideways call only slightly (best 30 vs 28
  of 35) and costs upright recall (best 30 vs 34). It does not justify
  dropping the turned views.
- Two of three rot90 seeds show far fewer boxes on empty frames, but seed 3002
  is worse than the deployed model there, so the effect is not reliable.

## Limits

- 35 test images; one or two boxes is within noise.
- Seed-to-seed spread is as large as the effect being tested, in both groups.
- Only exact 90° turns were tried, not small tilts.
