# Can-shape model retrained with the team's damaged cans — 22 November 2026

Follow-up to [psu-can-condition](psu-can-condition.md) and
[damaged-set-readers-2026-11-14](damaged-set-readers-2026-11-14.md). The user
asked for the can model to be retrained on this machine, adding the damaged-can
photos and webcam frames they had uploaded.

## Reproducing v1

The original v1 checkpoint was not on this machine. The official archive was
downloaded; its SHA-256 matches the recorded one (`47152bed…142c2`). After
`prepare_psu_condition.py` and an unchanged `train_can_condition.py`,
`runs/condition/psu-can-mobilenet-v1/best.pt` exists again:

- Balanced accuracy on the Portland State test set: 99.46%, as recorded.
- Confusion matrix: 458/2 and 3/457 (recorded: 459/1 and 4/456).

This is a new file, not the original one. The live scanner loads this path
automatically if the file exists.

## Local data

`scripts/can_condition_local.py crops --device 0` makes container crops the way
the live app does:

- It runs the app's own detector on a live request, which includes the face
  filter.
- It takes the top box, whatever class it was given.
- It pads the box 7% in x and 4% in y, like `detector.js itemCrop`.

From each video segment it takes at most 60 frames. Labels come from the draft
damaged-set file. "Light" damage (dented, shape mostly kept) is never trained on,
only reported.

| Group | Label | Crops | Detected as `metal_can` | Frames not detected |
|---|---|---:|---:|---:|
| Pokka (phone + 2 webcam segments) | crushed | 72 | 61 | 33 |
| Pokka phone | intact / light | 4 / 3 | 4 / 3 | 0 |
| Coke Zero phone | crushed | 6 | 2 | 2 |
| Coke Zero webcam | light (not trained) | 59 | 59 | 4 |
| bandung clip | intact | 9 | 0 | 52 |
| fnn clip | intact | 6 | 0 | 54 |
| qoo clip | intact | 36 | 0 | 23 |

**The container detector is the bigger problem.** On the three intact-can clips
it found the can in only 51 of 181 frames, and it called every one of those
`plastic_bottle`. Live, those crops go to the bottle model or nowhere, so no can
model ever sees them. The crushed Pokka can is also missed in 33 frames.
Retraining the can model cannot fix either problem.

A first attempt that took the raw YOLO top box at 640 px mostly cropped the
user's face, which the model labels `plastic_bottle`. It was discarded.

## Training

`train_can_condition.py` is unchanged apart from recording `public_only`:

- The backbone is frozen and features are cached.
- Selection uses the Portland State validation set, and each run is scored
  once on the Portland State test set.
- The local crops (about 130) are added to the 2,944 Portland State training
  images, without oversampling.
- Records are split by physical can or by clip, so a held-out group is an unseen
  can, not an unseen frame of a can already trained on.

| Run | Local training data | Held out |
|---|---|---|
| `psu-can-local-heldout-coke-qoo` | Pokka, bandung, fnn | Coke Zero can, qoo clip |
| `psu-can-local-heldout-pokka-bandung-fnn` | Coke Zero (6 crushed), qoo | Pokka can, bandung and fnn clips |
| `psu-can-local-v2` | all local data | nothing (no independent local test) |

All three score 99.46–99.78% on the Portland State test set.

## Results on unseen cans

Predictions shown as intact / crushed / unclear (below 0.80). Only the held-out
rows are a fair test:

| Unseen group | v1 | Retrained without that group |
|---|---|---|
| Coke Zero crushed (6) | 0 / **6** / 0 | 0 / 5 / 1 |
| qoo intact (36) | 7 / 4 / 25 | **27** / 1 / 8 |
| Pokka crushed (72) | 19 / **33** / 20 | 33 / 12 / 27 |
| bandung + fnn intact (15) | 1 / 1 / 13 | **14** / 0 / 1 |
| Frozen holdout, intact phone cans (34) | 10 / 14 / 10 | 5 / 15 / 14 (no Coke run), 12 / 11 / 11 (no Pokka run) |

`psu-can-local-v2` (trained on all of it) scores 4 / 15 / 15 on the frozen holdout.

## Reading

- **Intact webcam cans improve a lot.** v1 left most of them unclear. Retrained
  without the clip it was tested on, the model calls 41 of 51 intact.
- **Spotting an unseen crushed can does not improve, and got worse once.**
  Trained with only six Coke Zero crushed crops, the model called the unseen
  crushed Pokka can intact in 33 of 72 crops; v1 did so in 19. Two damaged cans
  are too few to teach "crushed" in this setting.
- **Intact phone cans in the frozen holdout are still called crushed about 40%
  of the time,** with or without the local data. No run fixes this.
- `psu-can-local-v2` fits every local crop. That says nothing about new cans,
  because it trained on all of them.

**Recommendation:** do not make v2 the scanner's can model yet. It is
better on intact webcam cans but no better at its real job, flagging crushed
cans. The next gains are:

1. Make the container detector find cans held in front of the user and call them
   `metal_can`. Today it calls them `plastic_bottle` or misses them.
2. Collect more damaged cans, at least five to ten more physical cans, before
   retraining this model again.

## Licence

`psu-can-local-v2` and both fold runs are marked `public_only: false`. They
combine Portland State images (licence not found, redistribution not cleared)
with private team images. The loader now accepts `public_only: false` and
reports it; before this, it accepted only public-only checkpoints. None of
these weights has been uploaded or committed.

## Reproduction

```powershell
$env:PYTHONPATH = "src;scripts"
.\.venv\Scripts\python.exe scripts/prepare_psu_condition.py
.\.venv\Scripts\python.exe scripts/train_can_condition.py
.\.venv\Scripts\python.exe scripts/can_condition_local.py crops --device 0
.\.venv\Scripts\python.exe scripts/can_condition_local.py manifest --heldout coke qoo --out data/interim/can-condition-local/manifest-heldout-coke-qoo.json
.\.venv\Scripts\python.exe scripts/train_can_condition.py --manifest data/interim/can-condition-local/manifest-heldout-coke-qoo.json --output runs/condition/psu-can-local-heldout-coke-qoo
.\.venv\Scripts\python.exe scripts/can_condition_local.py evaluate --weights runs/condition/psu-can-local-heldout-coke-qoo/best.pt
```

Use `--heldout pokka bandung fnn` for the other fold, and no `--heldout` for v2.
Scores are written to `runs/condition-eval/<run>-cans/result.json`.
