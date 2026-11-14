# Hand class in the container detector (2026-11-14)

Question: does adding a `hand` class (trained, then filtered out at inference) stop the scanner boxing fingers and hands as containers, without losing containers?

## Setup

- Data: `data/processed/container-hand-v1` (`scripts/build_hand_dataset.py`), which is the deployed base set `container-multi-v1-mix25-neg-real` with 1,558 reviewed photos relabelled. It adds 631 hand boxes (train 567, val 29, test 35) and has no hand-only negatives.
- Training: `scripts/train_hand_detector.py`, the same recipe as `mix25negreal-s` (yolo26s, 50 epochs, 640 px), seeds 3001–3003 → `runs/detect/hand-v1-s-seed300x`.
- App: `detector_app.py` passes `classes=` (every class except `hand`) to every predict. Two-class models are unchanged.
- Evaluation: for each of the 3 old and 3 new seeds, I ran `evaluate_full_scanner.py` (still and live), `record_live_sweep.py` and `analyse_live_phantoms.py`. Outputs are in `runs/detect/hand-eval-2026-11-14/`, with the log at `runs/detect/hand-eval-2026-11-14.log`. The deployed model is `mix25negreal-s-seed3003`.

Validation mAP50-95 for the hand class was 0.30–0.32, with hand recall about 0.40.

## Results

F1 is on the balanced test set (42 single-container and 24 multi-container photos). "Empty boxed" counts how many of the 207 empty holdout frames get any box. Replay figures use the deployed tracking rule: 2 hits, start ≥ 0.3, discovery views ≥ 0.7, window 6.

| Model | Still F1 single / multi | Live F1 single / multi | Empty boxed still / live | Sweep: empty frames boxed by 2+ calls | Replay: items confirmed (of 157) | Replay: empty frames with phantom | Replay: phantoms on labelled photos |
|---|---|---|---|---|---|---|---|
| old 3001 | 0.86 / 0.75 | 0.89 / 0.77 | 4 / 2 | 7 | 137 | 1 | 15 |
| old 3002 | 0.61 / 0.71 | 0.66 / 0.76 | 1 / 1 | 5 | 135 | 0 | 17 |
| **old 3003 (deployed)** | 0.89 / 0.72 | 0.89 / 0.78 | 5 / 3 | 27 | 135 | 1 | 11 |
| hand 3001 | 0.73 / 0.74 | 0.76 / 0.79 | 5 / 10 | 36 | 135 | 4 | 16 |
| hand 3002 | 0.83 / 0.75 | 0.85 / 0.75 | 24 / 29 | 70 | 132 | **26** | 13 |
| hand 3003 | 0.79 / 0.76 | 0.82 / 0.74 | 12 / 9 | 53 | 136 | 7 | 15 |

Empty frames that get a full-frame box (confidence ≥ 0.3) in the sweep, by clip:

| Model | clip2-person (87) | clip5-dim-room (46) | clip6-empty-hands-1 (30) | clip6-empty-hands-2 (44) |
|---|---|---|---|---|
| deployed | 0 | 0 | 1 | 0 |
| hand 3001 | 0 | 0 | 3 | 1 |
| hand 3002 | 0 | 0 | 24 | 2 |
| hand 3003 | 0 | 0 | 7 | 0 |

## Reading

- **The hand class made the hand problem worse, not better.** On `clip6-empty-hands-1`, the hand models put a `plastic_bottle` box on 3–24 frames, against 1 for the deployed model. On raw single-pass predictions, `hand-v1-s-seed3002` boxed a container on all 30 frames, mostly one tall region at 0.6–0.9 confidence. It never predicted a `hand` box on any of those frames.
- **The hand class does not transfer to the user's camera.** Hand recall is about 0.40 on validation and 0/30 on the real webcam hand clip. The training hands come from container photos, mostly hands holding a container. A likely cause (not verified) is that the model learned to associate the hand region with a nearby bottle rather than learning "hand, not a bottle".
- **No gain on containers.** Live single-container F1 is 0.76–0.85, against the deployed model's 0.89. Multi-container F1 is about the same. Confirmed items are 132–136, against 135 for the deployed model.
- **Seed noise is large in both recipes** (old seed 3002 has single-container F1 of 0.61). Even so, all three hand seeds box more empty frames than all three old seeds.

## Decision

Keep the deployed `mix25negreal-s-seed3003`; `configs/runtime-models.json` is unchanged. The `classes=` filter in `detector_app.py` is harmless with two-class models and can stay for a later hand model.

## What would likely help instead

Hard negatives from the actual camera would likely help: empty hands, raised hands and arms, with no container in frame. These would be added as empty-label images, or as `hand` boxes on hands that are *not* touching a container. The current hand labels all come from container photos. Test any new model on held-out webcam hand clips that were not used in training.

## Follow-up: empty-hand frames as negatives, no hand class

New data: three webcam clips of empty hands, raised arms and a face, with no containers (`data/raw/empty-hands-2026-11-14/`, filmed 17:23–17:24). Every 10th frame went to `no-container-frames/train/clip7-empty-hands-0/1/2`, 155 frames in all, each checked by eye. `scripts/build_hand_negatives_dataset.py` adds them to the deployed two-class set as empty labels, three copies each like the existing `neg-clip*` frames, giving `data/processed/container-mix25-neg-real-hands` (train 2,519 images, against 2,054). Training used the same recipe, seeds 3001–3003 (`runs/detect/handneg-s-seed300x`). The evaluation is the same as above, and the `clip6-empty-hands` holdout clips were not trained on. Log: `runs/detect/handneg-train-eval.log`.

Validation mAP50-95 was 0.880 / 0.868 / 0.875, against 0.892 / 0.886 / 0.892 for the deployed recipe.

| Model | Still F1 single / multi | Live F1 single / multi | Empty boxed still / live | Replay: items confirmed (of 157) | Replay: empty frames with phantom | Replay: phantoms on labelled photos |
|---|---|---|---|---|---|---|
| old 3001 | 0.86 / 0.75 | 0.89 / 0.77 | 4 / 2 | 137 | 1 | 15 |
| old 3002 | 0.61 / 0.71 | 0.66 / 0.76 | 1 / 1 | 135 | 0 | 17 |
| **old 3003 (deployed)** | 0.89 / 0.72 | 0.89 / 0.78 | 5 / 3 | 135 | 1 | 11 |
| handneg 3001 | 0.81 / 0.77 | 0.88 / 0.78 | 11 / 3 | 137 | 2 | 13 |
| handneg 3002 | 0.83 / 0.70 | 0.85 / 0.75 | 1 / 2 | 135 | 2 | 27 |
| handneg 3003 | 0.80 / 0.68 | 0.81 / 0.74 | 4 / 7 | 128 | 6 | 22 |

The next table counts, in the live sweep, the empty holdout frames with a box the tracker would keep (full frame ≥ 0.3 or discovery view ≥ 0.7). Each cell is frames, then calls in brackets.

| Model | clip2-person (87) | clip5-dim-room (46) | clip6-empty-hands-1 (30) | clip6-empty-hands-2 (44) |
|---|---|---|---|---|
| old 3001 | 0 | 0 | 1 (46) | 0 |
| old 3002 | 0 | 0 | 2 (2) | 2 (2) |
| old 3003 (deployed) | 3 (3) | 0 | 2 (49) | 3 (3) |
| handneg 3001 | 0 | 0 | 1 (48) | 1 (47) |
| handneg 3002 | 3 (4) | 0 | 2 (49) | 4 (4) |
| handneg 3003 | 1 (1) | 0 | 3 (49) | 10 (244) |

Reading:

- **No improvement on the hand holdout.** The persistent phantom (`clip6-empty-hands-1/f0150`, about 48 calls) appears in every model with or without the new frames. On `clip6-empty-hands-2` the new models are equal or worse, and seed 3003 creates a new phantom that repeats on 244 calls.
- **Slight loss on containers.** Validation is 0.01–0.02 lower on every seed, single-photo F1 is lower, and seed 3003 confirms 128 instead of 135 items.
- The webcam hands were already almost never boxed by the deployed model (clip6-empty-hands-2 has 3 frames, each on one call), and the tracker drops most of those. The real remaining problem is the single f0150 frame, a washed-out person with raised hands, which these clips do not resemble closely enough to fix.

Decision: keep `mix25negreal-s-seed3003`. Neither the hand class nor the hand negatives beat it on this test.

## Follow-up: held containers on the user's webcam

The user's finger boxes appeared while they were *holding* a container. On labelled val/test photos with hands (58 images), no model, the deployed one included, put a container box mostly on a hand (`runs/detect/hand-eval-2026-11-14/finger-boxes.json`). So I replayed the live path instead: every discovery view, keeping full-frame boxes ≥ 0.3 and discovery boxes ≥ 0.7. It ran on every 30th frame of the user's two damaged-container webcam videos (`data/raw/damaged-2026-11-14/webcam/`, 78 frames, recorded 16:36, before the clip7 hand clips, same room). The frames are unlabelled; each one I checked has one held can, except about 2.

| Model | Frames with a box on the bright door/curtain strip | Frames with 2+ separate boxes | Frames with no box |
|---|---|---|---|
| deployed | 27 | 30 | 8 |
| handneg 3001 | 0 | 0 | 32 |
| handneg 3002 | 0 | 5 | 12 |
| handneg 3003 | 0 | 13 | 10 |

From contact sheets, the deployed model's extra boxes are of two kinds:
- a tall `metal_can` box on the bright door/curtain strip left of the user, in about 1 in 3 frames;
- discovery-view boxes covering the hand and fingers beside or below the can.

The hand-negative models remove the strip box entirely and most hand boxes, but they miss more held cans. Seed 3001 boxes nothing on 32 frames. Seed 3002 is the best trade-off here, though it was among the weaker seeds on the balanced test set: live single-container F1 0.85 against 0.89, and 27 phantoms on labelled photos against 11. Caveats: the training clips were filmed in the same room, so part of the gain is "learned this background"; the cans are heavily crushed; and there are no labels, so the counts are approximate.

Live trial (2026-11-14): the user ran the local app with `handneg-s-seed3002` (`--weights`/`--bulk-weights`, port 8774) on their webcam while holding containers. They reported no finger boxes. Not yet deployed: `configs/runtime-models.json` still names `mix25negreal-s-seed3003`.
