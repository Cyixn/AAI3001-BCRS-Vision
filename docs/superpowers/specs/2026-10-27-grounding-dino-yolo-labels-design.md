# Grounding DINO labels for retraining the YOLO container detector: design

Date: 2026-10-27. Deadline: about 2026-11-10.

## Why

The deployed scanner model is the YOLO container detector
(`pilot50-yolo26n-seed3001`). In a live webcam test on 2026-10-27 it labelled a
held Coke Zero can "plastic bottle" in 111 of 112 frames. Its training split had
only 8 distinct cans. The project mimics a BCRS reverse vending machine, so the
deployed model must stay a single YOLO detector.

Two large image sets have no boxes yet:

- Kaggle "Drinking Waste Classification" (CC0): 1,060 can and 1,508 PET bottle
  photos in `data/external/drinking-waste/`. Type is known from the folder. Our
  own detector boxed only 461 of them.
- 256 BCRS-logo close-ups in `data/interim/drive-2026-10-26/BCRS_Logo_Collation (Close-Up)/`:
  hand-held containers in shops, many distinct cans. Type is not recorded.

Grounding DINO (an open-vocabulary detector) draws boxes on these. It is used
**only to label training data**. It is never deployed.

## Goal and success test

A retrained YOLO detector that tells cans from bottles better than the current
one, compared on the **same reviewed test split** (`container-drive-v1` test:
35 photos, 6 can groups, 7 bottle groups) with the existing scanner-style
evaluation (`scripts/evaluate_container_scanner.py`: correct class and IoU ≥ 0.5
at the scanner threshold).

**Baseline:** `container-drive-v1-seed3001`. It was trained from the pilot50
weights on the same `container-drive-v1` train split, with the same recipe. The
new model differs from it **only** in the added Grounding DINO data, so any gain
can be credited to those labels. The deployed pilot50 is also reported, for
reference.

**Seeds:** 3 seeds for the new recipe and 3 for the baseline recipe (3001 already
exists; 2 more are added). With only about 6 can groups in test, one seed is too
noisy.

**Pass:** the median can hits across the new seeds beat the median baseline can
hits by at least 2 photos. Median bottle hits drop by at most 1 photo. Results go
in an experiment note, including failures. The new model is **not** activated in
the scanner unless it passes **and** the user agrees.

**Amendment (plan writing, 2026-10-27):** 49 of the 117 `checked` queue boxes
were reviewed after `container-drive-v1` was built, so the baseline above never
saw them. To keep "only the Grounding DINO data differs", the comparison uses a
**new baseline**, *base*: `container-drive-v1` plus those 49 boxes, trained with
the same recipe for 3 seeds. `container-drive-v1-seed3001` and pilot50 are
reported for reference.

**Known caveat (stated in the note):** pilot50 used 10 of today's test photos
to pick its best checkpoint. Both the baseline and the new model start from
pilot50, so they share this small advantage, and the comparison between them
stays fair.

## Non-goals

- Deploying Grounding DINO or DINOv2, or adding them to the scanner.
- Changing the close-up classifier (it stays in the code, off by default).
- Mark detection, barcode reading, eligibility rules, face guard.

## Anti-goals (failure even if it "works")

- Test-split images, or images of a test-split product, in training.
- Logo close-ups trained with a type the user has not confirmed.
- Unboxed containers left in training images (YOLO would learn "not a container").

## Constraints

- The user spends about 20–30 minutes confirming logo close-ups in the existing
  annotation workbench. Everything else is done by the builder.
- Installing `transformers` and downloading a Grounding DINO checkpoint from
  Hugging Face (about 700 MB) is approved with this design.
- Hardware: RTX 5060 8 GB.

## Decided

### 1. Grounding DINO labelling

- Model: Hugging Face `IDEA-Research/grounding-dino-base` (or `-tiny` if base is
  too slow or does not fit), via `transformers`, prompt
  `"aluminium can. plastic bottle."`.
- Each image gets every box Grounding DINO returns above its thresholds, with its
  phrase and score, saved to a local JSONL beside the images (ignored by git).

### 2. Kaggle photos (automatic)

- Type comes from the folder (`AluCan` → `metal_can`, `PET` → `plastic_bottle`).
- *(Builder's call)* Keep an image only if exactly one confident box is found
  (Kaggle photos show one container). Images with zero or several boxes are
  dropped. The kept count per class is reported.
- If Grounding DINO's phrase disagrees with the folder (for example "plastic
  bottle" on an `AluCan` image), the image is dropped. The count is reported.
- Train-only. Exact duplicates (SHA-256) of test images are dropped.

### 3. Logo close-ups (user confirms)

- Grounding DINO's boxes seed a new workbench queue,
  `data/annotations/logo-closeups-queue.jsonl`. The hand-held container is the
  box nearest the image centre with the largest area. Its type is pre-filled from
  Grounding DINO's phrase.
- The user opens the existing workbench and, per photo, accepts, fixes type or
  box, or marks `skip`. Only `checked` rows are used.
- *(Builder's call)* To avoid unboxed shelf containers, each confirmed photo is
  **cropped** to the confirmed box plus a margin (about 25% each side), and the
  box is re-expressed in the crop. If another Grounding DINO box overlaps the crop
  substantially, the photo is dropped.
- *(Builder's call)* Product grouping by barcode where one is decoded (existing
  `zxing-cpp`); otherwise by capture-time burst, as in
  `scripts/seed_drive_annotation_queue.py`. Any group whose barcode matches a
  test-split product is excluded.
- Only 2 of the 13 test products have a recorded barcode, so barcodes alone
  cannot block leaks. Two extra guards:
  1. The builder tries to decode barcodes from the 35 test photos and adds any
     it finds to the exclusion list.
  2. Each queue row's notes list the test products by name (for example Sencha
     Green, Sencha Orange, Vida). During review, the user marks `skip` on any
     close-up of one of them.
- Kaggle photos are a different product pool (other region and era). Exact
  duplicates are blocked by SHA-256. The remaining risk is accepted and stated
  in the note.

### 4. YOLO dataset and training

- Train split: reviewed `container-drive-v1` train boxes, checked queue boxes
  not in the test split, Kaggle boxes, and confirmed logo crops. Validation and
  test splits: unchanged from `container-drive-v1`.
- Start from the pilot50 weights, with the same settings as the baseline run
  (`container-drive-v1-seed3001/run_summary.json`: 50 epochs, image size 640,
  batch 8, patience 15, GPU). Training settings are not tuned, so the only
  difference is the data.
- *(Builder's call)* Class balance by repeating can images in the train list if
  cans are still under a third of boxes.

### 5. Evaluation and note

- Run `scripts/evaluate_container_scanner.py` on the old and new weights over the
  same test split. Report bottle and can hits, extra boxes, and per-class
  Ultralytics mAP50.
- Experiment note in `docs/experiments/`. Optionally a live check with the user.

## Left to the builder

- Grounding DINO thresholds, base vs tiny, crop margin, epochs and image size.
- File and script names, following existing conventions; tests for the pure
  parts (box selection, crop re-expression, grouping, split exclusion).
