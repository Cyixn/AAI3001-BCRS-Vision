# Deposit Mark close-up experiment, 2026-09-26

This is an experimental localization model, **not a working Deposit Mark check**.
The live scanner remains on the bottle/can checkpoint and does not load these
weights.

The dataset combines the frozen pilot photos and first-pass pilot mark boxes
with the 20 reviewed Drive photos in
`data/annotations/deposit-mark-drive-review.jsonl`. It has 65 photos and 32
marked symbol boxes. Of those, 39 photos (23 boxes) are for training, 9 photos
(4 boxes) for validation, and 17 photos (5 boxes) for held-out testing. The
20 new photos show 13 physical items in 12 split groups: the two Young Coconut
cans co-occur and stay together. All views of the FairPrice water bottle
(DM-001), including the side without a visible mark, are in test. The Pepsi
close-up (DM-009) is in validation. No repeated physical-container views cross
splits. The old held-out marked products were visually checked against the new
collection and are different products. The new box annotations are reviewed;
the 11 pilot mark boxes remain provisional.

The reproducible export command is:

```sh
python -m bcrs_vision.data.mark_closeups \
  data/splits/pilot50-v1-seed3001.jsonl \
  data/examples/deposit-mark-boxes-starter.json \
  data data/annotations/deposit-mark-drive-review.jsonl \
  data/processed/deposit-mark-closeups-v1
```

YOLO26n was initialized from the pilot bottle/can checkpoint and trained for
up to 20 epochs at 960 pixels on CPU, with seed 3001 and early stopping after
the validation score stopped improving. The command and full configuration are
recorded in `runs/detect/deposit-mark-closeups-v1-960/run_summary.json`.
The best weights are retained in that run's `weights/best.pt`.

On the untouched 17-image test set, mAP50 was **0.104**, recall **0.20**, and
the model found only **1 of 5 marked photos** at 0.25 confidence and 0.5 IoU.
It made two wrong mark boxes on a marked Vida can. It produced no boxes on the
12 photos with no annotated visible mark at this threshold. Increasing
inference size to 1280 pixels found **0 of 5** marks. An exploratory 1024-pixel
overlapping-crop pass still found only **1 of 5** and added detections on three
negative views. These further checks were made after viewing the main test
result, so they are diagnostic rather than independent model selection.

This does not justify a green Deposit Mark checklist item or live mark boxes.
Before requesting new photos, review the existing C04 body-photo queue:
16 images are already flagged as showing a mark, including views from three
product groups outside the pilot. Those are visibility labels, not localized
mark boxes, so they need box review and group reconciliation before training.
If that still leaves the held-out result weak, prioritize **10–15 new physical containers**, not
more angles of the same ones: one sharp mark close-up and one wider body/back
view per item, linked by a single container ID. Also capture a handful of
challenging non-mark recycling logos and mark-absent sides as negatives. Keep
several new containers entirely untouched for testing. This is a practical
next batch size, not a promised accuracy threshold; evaluate before asking the
team for more.

Follow-up: the C04 review, group-safe export and second experiment are recorded
in `docs/experiments/deposit-mark-c04-2026-09-26.md`.
