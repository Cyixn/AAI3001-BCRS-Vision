# Close-up bottle/can classifier: design

Date: 2026-10-27. Deadline: about 2026-11-10 (two weeks).

## Why

In the live webcam scanner, a can held up to the camera is scored only 30–40%
and is often confused with a plastic bottle. Users hold the container
**5–7 cm from the webcam so it fills the frame**. The current YOLO detector was
trained on whole, in-focus phone photos, mostly with the container small in
frame, and had only 8 distinct cans in its best training split. A frame that is
mostly one partly visible, slightly blurred container looks unlike anything it
was trained on.

At this distance the question is "what is this frame mostly showing?", which
is image classification, not detection.

## Goal and success test

- Container held 5–7 cm from the webcam, filling the frame.
- The correct class (plastic bottle / metal can) reaches **≥ 80%** confidence.
- Rotating the container should raise confidence; the result may take a few
  seconds of rotating.

**Pass condition**, measured on the webcam check clips (below): on every clip,
the correct class reaches ≥ 80% within the first 5 seconds, and the wrong class
never reaches 80% on any clip. Results are recorded in an experiment note,
including failures.

## Non-goals

- Improving detection at a distance, batch counting, or multi-item scenes.
- Retraining or replacing the YOLO container detector.
- Changing eligibility rules, the mark model, barcode reading or the face guard.

## Anti-goals (failure even if it "works")

- Raising displayed scores cosmetically (rescaling, minimum floors). The
  displayed number must be the calibrated model probability.
- Any frame from the webcam check clips used for training or augmentation tuning.
- A classifier that passes because it always says "can" (the check set must
  contain bottles).

## Constraints

- The user can spend about 3 hours: about 1 hour reviewing the pending Drive
  boxes (section 2a), about 30 minutes recording check clips, and the rest
  reviewing results. The builder does everything else.
- No new photos are taken for training. Training relies on existing photos,
  including the pending Drive boxes once the user has reviewed them.
- Hardware: RTX 5060 laptop GPU (8 GB). The scanner must stay responsive; the
  classifier runs at most at the scanner's existing analysis rate.
- No new heavy dependencies unless the first candidate fails (see "Model").

## Decided

### 1. Check set (user records it)

- Several cans the user provides, plus 2–3 plastic bottles. Prefer products not
  in the training photos.
- One clip of about 10 seconds per container, on the scanner's webcam, held at
  5–7 cm and slowly rotated.
- Files go to `data/check/webcam-closeup/`, named
  `<metal_can|plastic_bottle>__<product>.<ext>`. This folder is ignored by git
  like other local data and is **never** read by training code.

### 2. Training data (existing photos only)

- Source: reviewed container boxes from the `container-drive-v1` train split
  (105 images, 15 distinct bottles, 8 distinct cans). The `checked` boxes in
  `drive-2026-10-26-queue.jsonl` are already inside `container-drive-v1`, so
  they add nothing. The test split stays untouched and keeps whole product
  groups together, as elsewhere in the project.
- *(Builder's call)* Also use existing close-up photos whose container type is
  known from review: the deposit-mark close-up and C04 intake photos, for
  product groups not in the test split. Close-ups are the closest existing
  match to a 5–7 cm webcam view. Boxes that are still `pending` (unreviewed)
  are never used.
- Pending Drive boxes the user reviews (section 2a) and marks `checked` are
  added to training. Groups that belong to the photo test split stay in the test
  split; new groups are assigned to train or validation by whole product group.

### 2a. Review the pending Drive boxes (user, first)

This step comes before any training run, because more distinct cans is the
largest expected gain.

- Queue: `data/annotations/drive-2026-10-26-queue.jsonl`. On 2026-10-27 it had
  118 `pending` boxes from 29 product groups (plus 68 `checked`, 8 `skip`).
- The user reviews them in the existing annotation workbench, setting the class
  (`plastic_bottle` / `metal_can`), fixing the box, or marking `skip`:
  `.venv\Scripts\python.exe -m bcrs_vision.annotation_workbench data/annotations/drive-2026-10-26-queue.jsonl --images-root data --port 8767`
- Estimated time is about 1 hour (about 30 seconds per box). Partial progress
  is fine; whatever is `checked` when training starts gets used.
- After review, the builder reports the new count of distinct cans and bottles
  per split in the experiment note, before training.
- *(Builder's call)* A public bottle/can image set (for example Kaggle
  "Drinking Waste Classification") is **expected**, not optional, because 8
  distinct cans is the main risk. It is train-only and used only if its
  licence allows; if not, find another permissively licensed set. It must not
  appear in validation, test or the check set.
- *(Builder's call)* A third class, `other`, trained on the 38 reviewed
  background-only crops (from the robustness trial) plus hand/face/empty frames
  from public data, so a face or empty frame is not forced to "bottle" or "can".

### 2b. Validation and calibration *(builder's call)*

The validation split has only 2 distinct cans, which is too few to select a
model or fit calibration reliably. Model selection and temperature scaling
therefore use **grouped cross-validation** over train + validation (folds split
by product group), with the close-up simulation applied deterministically. The
photo test split is reported once at the end.

### 3. Simulated webcam close-ups (training augmentation)

Each training sample is generated from a reviewed box to look like a 5–7 cm
webcam frame:

- a random crop covering part of the container: 30–100% of the box, allowed to
  cut off the top, bottom or sides, so caps, ring-pulls, seams and labels each
  appear alone;
- any rotation;
- defocus and motion blur;
- downscaling then upscaling, JPEG compression and sensor noise;
- brightness, contrast, white-balance and colour shifts.

### 4. Model

Follow the existing `condition_preview.py` pattern: a torchvision ImageNet-
pretrained backbone with a 2-class head, a checkpoint containing classes,
temperature and threshold, temperature scaling fitted on validation, and an
"unclear" label below 0.8.

- Candidate A: an ImageNet-pretrained torchvision backbone (MobileNetV3-Large
  or EfficientNet-B0), fine-tuned.
- Candidate B (only if A fails the pass condition): a frozen self-supervised
  backbone (for example DINOv2-small) with a trained linear head.

Model selection uses the grouped cross-validation in 2b. Each candidate is run
on the check clips once after selection; the check clips are not used to
choose hyperparameters.

### 5. Scanner integration

- A new module beside `condition_preview.py` and a new scanner endpoint. It
  classifies the **centre of the frame** (central square, about 70% of the
  shorter side). It runs on the same sampled frames the scanner already
  analyses.
- The browser keeps a short rolling average of the class probabilities
  (about the last 2 seconds of analysed frames). It shows "Plastic bottle" or
  "Metal can" with the averaged calibrated probability once one class reaches
  80%; otherwise it keeps today's neutral "Container" label.
- Enabled with a command-line weights flag, like `--condition-weights`. Without
  the flag the scanner behaves exactly as today.

### 6. Evaluation script

A script reads the check clips, samples frames at the scanner's analysis rate,
applies the same centre crop and rolling average, and reports per clip: time
to first ≥ 80% correct, peak correct probability, whether the wrong class ever
reached 80%, and overall pass/fail.

## Left to the builder

- Exact backbone size, input size, epochs and augmentation strengths.
- Exact rolling-window length (about 2 seconds) and centre-crop fraction.
- Whether to use the optional public dataset, after checking its licence.
- File and endpoint names, following existing conventions.
- Tests in the style of `tests/test_condition_preview.py`.

## Amendment, 2026-10-27: webcam training clips

Live test with `closeup-v2-public` (photo + public data) failed: on the user's
webcam the model scored "can ≈ 0.6" on the can **and** on face-only or
curtain-only frames, so it was not discriminating. The user held the can about
20–30 cm away, not 5–7 cm, so the centre square showed can, hand, curtain and
face. Photo-trained patches did not transfer to this camera and room.

Decided with the user:

- The user records **webcam training clips** with the scanner's webcam into
  `data/webcam-train/` (git-ignored), named
  `<metal_can|plastic_bottle|other>__<product>__<n>.<ext>`. `other` clips
  show a face, empty hands, or the room with no container.
- Frames are sampled from these clips, labelled by file name, and grouped by
  product so cross-validation never splits one product across train and
  validation. The training input is the same 0.70 centre square the scanner
  uses.
- Products recorded for training are **never** used in the check clips
  (`data/check/webcam-closeup/`). The user keeps at least 2 cans and 1 bottle
  unrecorded for the check set.
- Model selection reports out-of-fold scores on webcam frames separately,
  because those match live use.
- The "little or no new live data" constraint is lifted for this step.
