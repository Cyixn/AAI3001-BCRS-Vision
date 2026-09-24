# Deposit Mark localization starter experiment

Date: 2026-09-23. This is a feasibility run, **not a usable Deposit Mark detector**.

Eleven first-pass mark bounding boxes were located on pilot photos. The source
image-level visibility labels had been reviewed, but the new boxes have not
been independently reviewed. One image labelled visible was too blurred to
localize; four images labelled unclear were excluded. Images labelled
not-detected were used as negative examples, not as proof that the container
lacks a mark.

The exporter in `bcrs_vision.data.mark_dataset` uses complete physical-container
groups across splits. The resulting dataset has 24 train images (6 positive),
8 validation images (3 positive), and 13 held-out test images (2 positive).
This small count of positive **containers**, not the total number of photos,
is the main limitation.

Run: YOLO26n, 1280-pixel input, batch 2, up to 30 epochs, seed 3001. It stopped
after 11 epochs. On the two held-out positive images, recall was **0**; test
precision and mAP were also **0**. The checkpoint is kept locally under
`runs/detect/deposit-mark-starter-1280/` but is deliberately not connected to
the live scanner. Showing its boxes would imply capability it did not
demonstrate.

Next: add correctly grouped, original-resolution mark close-ups from more
distinct physical containers, plus views where the mark is absent from the
visible side. Review the mark boxes, then repeat a group-safe train/validation/
test run. Only integrate a model that detects unseen marks with acceptable
false-positive behaviour.

## Original-photo augmentation attempt

The 42 original C01 uploads are six views each of seven physical containers,
not 42 independent containers. Four clear, original-resolution Deposit Mark
views were provisionally boxed on C01-003, C01-004, C01-006 and C01-007.
All seven C01 containers were already assigned to **train** in the frozen
pilot split, so adding these views does not contaminate validation or test.
Other logos (including the Healthier Choice seal) were not marked as the BCRS
Deposit Mark. The extra boxes are recorded in
`data/examples/deposit-mark-c01-originals-boxes.json`.

The second export had 28 train images (10 positive), 8 validation images
(3 positive), and the same 13 held-out test images (2 positive). A fresh
YOLO26n run at 1280 pixels for 30 epochs was evaluated on that test set.
Its test mAP50 was **0.039**. The precision/recall sweep reported precision
**0.00051** and recall **1.0** at a very low confidence threshold; at a
practical 0.25 confidence threshold it produced **zero boxes across all 13
test images**, including both marked positives. It therefore still cannot
support a reliable live Deposit Mark box or refund decision. The weights are
retained locally at `runs/detect/deposit-mark-c01-augmented-1280/weights/best.pt`
for reproducibility but are **not** connected to the scanner.

The next useful data is sharp, original-resolution close-up and full-container
views from **additional distinct physical containers**, with each container's
photos kept together. The team need not draw boxes; the marks can be boxed
after upload. The present 42 C01 originals increased view diversity but not
the number of independently testable containers.
