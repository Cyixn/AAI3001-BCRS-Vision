# Deposit Mark C04 follow-up, 2026-09-26

This is a second experimental mark-localization dataset and model. The live
scanner remains on its bottle/can checkpoint until held-out mark detection is
reliable enough to justify a live mark box.

The C04 body queue had 16 photos labelled `deposit_mark_visibility=visible`.
Visual review found a clear seventeenth mark in `Chi BCRS MARK.jpg`, where the
visibility field had been left blank. All 17 symbols have first-pass localized
boxes in `data/annotations/deposit-mark-c04-review.jsonl`. Two other blank
visibility fields became explicit mark-negative views after visual inspection.
The box contact sheet is at
`data/interim/deposit-mark-c04-first-pass-contact-sheet.jpg`. These annotations
are assistant first passes, not a second person's independent review.

The C04 photos represent eight physical-container groups, five of which also
have views in the frozen pilot set. A new **mark-only** split moves all pilot
views of Milo, Nescafe and Redbull from the previous mark test split into train
together with their newly boxed C04 views. All Chi and Sanpellegrino views stay
in test; Sencha Green and Sencha Orange are in train; Vida is in validation.
The pilot50 split itself is unchanged. This avoids showing a training image of
the same physical bottle as a test image.

To reproduce the derived dataset after building `deposit-mark-closeups-v1` as
described in the previous experiment:

```sh
python -m bcrs_vision.data.mark_c04 \
  data/processed/deposit-mark-closeups-v1 \
  data/annotations/deposit-mark-c04-review.jsonl \
  data data/processed/deposit-mark-closeups-c04-v2
```

The derived dataset has 84 images and 49 mark boxes: train 56 images/34 boxes,
validation 11 images/6 boxes, test 17 images/9 boxes. The nine marked test
photos cover multiple whole physical-container groups. First-pass mark boxes
and provisional IDs for the three C04 groups absent from the pilot are recorded
in the manifest.

Training used the same bottle/can initialization, seed and 960-pixel input as
the previous mark experiment, for 20 CPU epochs. Configuration and best weights
are at `runs/detect/deposit-mark-c04-v2-960/run_summary.json` and
`runs/detect/deposit-mark-c04-v2-960/weights/best.pt`.

The held-out 17-image test set reached **0.661 mAP50**, **0.627 precision** and
**0.778 recall** in the detector's confidence sweep. At the concrete 0.25
confidence / 0.5 IoU operating point, it localized **7 of 9** marked photos
and drew a false mark box on **1 of 8** mark-negative photos. It missed the
small mark on a held-out Milo bottle and confidently boxed the large Vida brand
logo instead of the smaller mark on the held-out Vida can. It also falsely
boxed part of a Chi label at low confidence. The four new Chi and
Sanpellegrino marked test views were
localized correctly. The older and newer test sets differ, so this result is
not a controlled numerical improvement over the 0.104 mAP50 v1 result.

This is a substantial proof of feasibility but remains too small and
error-prone to make the live Deposit Mark checklist green. The scanner still
does **not** load these mark weights. The next low-effort improvement is to
review existing collection photos for mark-free brand logos and recycling
symbols, add useful hard negatives without splitting physical containers, and
repeat testing on untouched containers. If new photos become necessary, request
a small number of *different* physical containers with one readable mark
close-up and one wider matched body view each; extra angles of the same bottle
do not add independent test coverage.
