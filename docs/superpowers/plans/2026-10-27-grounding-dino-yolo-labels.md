# Grounding DINO labels for the YOLO retrain: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Box the Kaggle photos and the 256 BCRS-logo close-ups with Grounding DINO. Retrain the YOLO container detector on them, and compare it with a same-recipe baseline on the `container-drive-v1` test split.

**Architecture:** One offline labelling module (`grounding_labels.py`) has pure box-selection, phrase and crop helpers, plus one Grounding DINO runner. Four scripts use it:
1. Write raw detections.
2. Seed the logo review queue.
3. Build two YOLO datasets: *base* and *gdino*.
4. Train, then score per class.

Nothing in the scanner changes.

**Tech Stack:** Python 3.12, `transformers` (Grounding DINO, new), torch 2.14 + CUDA, Ultralytics 8.4.160, Pillow, zxing-cpp, unittest.

**Spec:** `docs/superpowers/specs/2026-10-27-grounding-dino-yolo-labels-design.md`

## Global Constraints

- Grounding DINO labels training data only. It is never imported by `detector_app.py` or the scanner.
- Model `IDEA-Research/grounding-dino-base` (fall back to `-tiny` only if base does not fit 8 GB). Prompt `"aluminium can. plastic bottle."`.
- Classes and ids are unchanged: `CLASS_IDS = {"plastic_bottle": 0, "metal_can": 1}`.
- The val and test splits are exactly those in `data/annotations/container-drive-v1.jsonl`. New data is train-only.
- Logo close-ups are used only when the row is `checked` in the workbench.
- No training image may share a SHA-256 with a test image, a test barcode, or a test container id.
- Training recipe for every run: start `runs/detect/pilot50-yolo26n-seed3001/weights/best.pt`, epochs 50, imgsz 640, batch 8, patience 15, device 0, workers 4. Seeds 3001, 3002, 3003.
- Pass: the median new can hits beat the median *base* can hits by ≥ 2 photos, and the median bottle hits drop by ≤ 1.
- Generated data stays out of git (`data/` paths). Code, tests and the experiment note are committed.
- Tests: `.venv/Scripts/python.exe -m unittest discover -s tests -p "<file>"`. tests/ is not a package. Scripts are imported via `sys.path.insert(0, <repo>/scripts)`.

## Review Focus

1. **EXIF-rotated phone photos.** Grounding DINO, the workbench and the crops must all use the `ImageOps.exif_transpose` view, or boxes land rotated. Task 1 test: a portrait-EXIF image yields upright width/height.
2. **The Grounding DINO phrase names both classes** (`"aluminium can plastic bottle"`) or neither. `class_from_phrase` returns `None`; the Kaggle image is dropped; the logo row is pre-filled with no class. Task 1 test.
3. **A logo photo with zero boxes.** The row is still queued with `bbox_xyxy: None`, so the user can draw one or skip it. Task 3 test.
4. **A confirmed box near the image edge.** The crop is clamped to the image, and the box re-expressed inside it stays in bounds. Task 4 test.
5. **Repeated can images.** Copies get distinct image ids so `export_yolo_dataset` does not raise on a duplicate filename. Task 5 test.

---

### Task 1: Grounding DINO helpers and raw detections

**Files:**
- Create: `src/bcrs_vision/grounding_labels.py`
- Create: `scripts/grounding_dino_boxes.py`
- Modify: `pyproject.toml` (add `"transformers>=4.51"` to the `train` extra)
- Test: `tests/test_grounding_labels.py`

**Interfaces:**
- Produces:
  - `PROMPT = "aluminium can. plastic bottle."`
  - `class_from_phrase(phrase: str) -> str | None`
  - `upright(path) -> PIL.Image.Image` (RGB, EXIF-transposed)
  - `GroundingDino(model_id: str, device: str, box_threshold: float = 0.35, text_threshold: float = 0.25)`, with `.detect(image) -> list[dict]`. Each dict is `{"bbox_xyxy": [x1,y1,x2,y2] (floats, rounded 1 dp), "phrase": str, "class_name": str|None, "score": float}`, sorted by score, descending.
  - The script writes JSONL lines `{"path": <posix path relative to --images-root>, "width", "height", "boxes": [...]}`.

- [ ] **Step 1: Install.** `.venv/Scripts/python.exe -m pip install "transformers>=4.51"`. Then check: `.venv/Scripts/python.exe -c "import transformers, torch; print(transformers.__version__, torch.__version__)"`. torch must still print `2.14.1+cu130`; if pip tried to replace torch, stop and report. Add the extra to `pyproject.toml`.
- [ ] **Step 2: Write failing tests.**
  - `test_phrase_maps_classes`: `"aluminium can"`→`"metal_can"`, `"can"`→`"metal_can"`, `"plastic bottle"`→`"plastic_bottle"`, `"aluminium can plastic bottle"`→`None`, `""`→`None`.
  - `test_upright_applies_exif`: save a 40×20 JPEG with EXIF orientation 6. `upright(path).size == (20, 40)`.
- [ ] **Step 3: Run.** `... -p test_grounding_labels.py`. Expect an ImportError failure.
- [ ] **Step 4: Implement.** Write the helpers and `GroundingDino`. Use `AutoProcessor` and `AutoModelForZeroShotObjectDetection.from_pretrained(model_id)`. Post-process with `processor.post_process_grounded_object_detection(outputs, inputs.input_ids, threshold=box_threshold, text_threshold=text_threshold, target_sizes=[(h, w)])`; the label key is `text_labels` if present, else `labels`. Run fp32 under `torch.inference_mode()`.
- [ ] **Step 5: Run tests.** Expect PASS.
- [ ] **Step 6: Write the script.** `scripts/grounding_dino_boxes.py <folder> --output <jsonl> [--images-root data] [--model IDEA-Research/grounding-dino-base] [--device cuda]`. It walks `.jpg/.jpeg/.png` recursively, resumes by skipping paths already in the output, and prints counts of images and of images with exactly one box. Run it on:
  - `data/external/drinking-waste` → `data/external/drinking-waste/grounding-dino.jsonl`
  - `"data/interim/drive-2026-10-26/BCRS_Logo_Collation (Close-Up)"` → `data/interim/drive-2026-10-26/logo-grounding-dino.jsonl`

  Expect 2,568 and 256 lines. Check `git status` shows neither file.
- [ ] **Step 7: Spot check.** Draw boxes for 6 random Kaggle and 6 random logo images into the scratchpad and look at them. If boxes are badly off, try `box_threshold` 0.25/0.45 once, and record the value used.
- [ ] **Step 8: Commit.** Commit the module, script, test and pyproject.

### Task 2: Kaggle records

**Files:**
- Modify: `src/bcrs_vision/grounding_labels.py`
- Test: `tests/test_grounding_labels.py`

**Interfaces:**
- Consumes: the Kaggle manifest (`records[*]` with `path`, `label`, `sha256`) and the Task 1 JSONL.
- Produces: `kaggle_records(manifest: dict, detections: dict[str, dict], test_hashes: set[str], images_root: Path, per_class: int = 400, seed: int = 3001) -> tuple[list[dict], dict]`. The list holds v1-style records:
  - `image_id "KAGGLE-<stem>"`, `image_path` relative to images_root
  - `width`, `height`
  - `objects: [{"class_name", "bbox_xyxy", "container_id": "KAGGLE-<stem>"}]`
  - `container_ids: ["KAGGLE-<stem>"]`, `session_id: "kaggle-drinking-waste"`, `collector_id: "KAGGLE"`
  - `split: "train"`, `review_status: "auto_grounding_dino"`

  The dict holds drop counts: `no_box`, `several_boxes`, `phrase_disagrees`, `test_duplicate`, `kept_<class>`.

- [ ] **Step 1: Failing test `test_kaggle_keeps_single_agreeing_box`.** Use 5 fake rows:
  - one can box with phrase "can": kept
  - zero boxes: `no_box`
  - two boxes: `several_boxes`
  - folder PET, phrase "can": `phrase_disagrees`
  - SHA in test_hashes: `test_duplicate`

  Assert exactly one record, with `split == "train"` and the counts above.
- [ ] **Step 2: Failing test `test_kaggle_caps_per_class_reproducibly`.** 10 valid can rows, `per_class=3`: 3 kept. Two calls return the same ids.
- [ ] **Step 3: Implement.** Use the detection key = manifest path made relative to images_root (posix). Cap with `random.Random(seed).sample` over sorted ids.
- [ ] **Step 4: Run tests.** Expect PASS.
- [ ] **Step 5: Commit.**

### Task 3: Logo close-up review queue

**Files:**
- Modify: `src/bcrs_vision/grounding_labels.py` (add `pick_held_box`)
- Create: `scripts/seed_logo_closeup_queue.py`
- Test: `tests/test_grounding_labels.py`, `tests/test_logo_queue.py`

**Interfaces:**
- Consumes: `taken_at`, `read_barcode` and `assign_groups` from `scripts/seed_drive_annotation_queue.py` (import, do not copy), and the Task 1 logo JSONL.
- Produces:
  - `pick_held_box(boxes: list[dict], width: int, height: int) -> int | None`: the index maximising `area/(w*h) * (1 - d)`, where d = (distance from box centre to image centre) / (half the image diagonal).
  - `test_barcodes(v1_records, images_root) -> set[str]`: barcodes decoded from upright test images, plus the digits of `bc-…` test container ids.
  - Queue file `data/annotations/logo-closeups-queue.jsonl`, with rows in the workbench schema (same keys as `seed_drive_annotation_queue.build_records`):
    - `image_id "LOGO-1027-<nnn>"`, `status "pending"`
    - `class_name` from the phrase (may be None), `bbox_xyxy` from `pick_held_box` (may be None)
    - `box_origin "grounding_dino"`, `suggestion_confidence` = the score
    - `group` from `assign_groups`, `collector_id` "LOGO"
    - `notes` always starting `"Skip if this is a test product: Sencha Green, Sencha Orange, Vida, or the C02 test containers."`

- [ ] **Step 1: Failing tests.**
  - `test_pick_prefers_large_central_box`: a 100×100 image with a small centre box and a large corner box, and a large centre box → picks the large centre one. An empty list → `None`.
  - `test_queue_drops_test_barcode_groups`: build rows from 3 fake photos; one has a barcode in the test set. Its group is absent from the output. A photo with no boxes keeps `bbox_xyxy None`. Every note starts with the skip sentence.
- [ ] **Step 2: Run the tests; they fail.**
- [ ] **Step 3: Implement.** Put `pick_held_box` and `test_barcodes` in the module, and `build_logo_queue(photos, detections, excluded_barcodes) -> list[dict]` in the script. Order the output like `ordered()`, but use the Grounding DINO class (cans first). Also print how many test barcodes were found, and the group count.
- [ ] **Step 4: Run the tests; they pass.**
- [ ] **Step 5: Seed the queue.** Run the script and check it has ≤ 256 rows. Start the workbench and load one row in the browser: the box sits on the hand-held container. Command:
  `.venv\Scripts\python.exe -m bcrs_vision.annotation_workbench data/annotations/logo-closeups-queue.jsonl --images-root data --port 8767`
- [ ] **Step 6: Commit** the code and tests. The queue file follows the project's existing convention for `data/annotations` (check `git check-ignore`; commit it if annotations are tracked).

### Task 4 (user): Confirm logo close-ups

- [ ] The user reviews `logo-closeups-queue.jsonl` in the workbench (about 20–30 minutes). Accept, fix the class or box, or mark skip, including skipping any test product.
- [ ] The builder reports the counts: checked per class, skipped, and distinct groups.

### Task 5: Logo crops and the two datasets

**Files:**
- Modify: `src/bcrs_vision/grounding_labels.py` (add `crop_around`)
- Create: `scripts/build_container_gdino_dataset.py`
- Test: `tests/test_grounding_labels.py`, `tests/test_gdino_dataset.py`

**Interfaces:**
- Consumes: `kaggle_records` (Task 2), the checked queue rows (Task 4), `export_yolo_dataset(records, images_root, output_dir)`, and `data/annotations/drive-2026-10-26-queue.jsonl`.
- Produces:
  - `crop_around(box, others, width, height, margin=0.25, max_other_inside=0.30) -> tuple[list[float], list[float]] | None`. It returns `(crop_xyxy, box_in_crop)`. The crop is the box grown by `margin`×its width/height on each side, clamped to the image. It returns None if any other box (ignore others with IoU ≥ 0.7 with `box`) has ≥ `max_other_inside` of its area inside the crop.
  - `base_records(v1, queue) -> list[dict]`: v1 records, plus checked queue rows not already in v1 (matched by `image_path`) whose `group` is not a v1 test/val container id. Those rows are converted as in `build_container_c04_dataset.build_records`, with split `"train"`.
  - `balance_cans(records, min_share=1/3) -> list[dict]`: while `metal_can` boxes are < `min_share` of train boxes, append copies of train can records with `image_id + "-r<k>"`. The copies are in a stable order.
  - CLI: `scripts/build_container_gdino_dataset.py --variant {base,gdino} --output data/processed/container-drive-v2-<variant>`. It writes upright crops to `data/interim/logo-crops/<image_id>.jpg` (quality 95) and `<output>/build_report.json` (counts per split and class, drops by reason, number of can copies, leakage checks).

- [ ] **Step 1: Failing tests.**
  - `test_crop_grows_and_reexpresses`: box [40,40,60,80] in 100×100 → crop [35,30,65,90], box_in_crop [5,10,25,50].
  - `test_crop_clamps_at_edge`: box [0,0,20,20] → crop starts at 0, and box_in_crop stays within the crop size.
  - `test_crop_drops_shelf_container`: an other box fully inside the crop → None. An other box with IoU 0.9 with the held box → ignored.
  - `test_base_adds_new_checked_rows_train_only`: a v1 with a test container `C02-t019`, and a queue with rows (a) already in v1, (b) new with group `C02-t019`, (c) new with group `C05-t001`, (d) pending. Only (c) is added, as train.
  - `test_balance_cans_unique_ids`: 1 can and 6 bottle train records → can share ≥ 1/3, all image ids unique, val/test untouched.
  - `test_gdino_build_has_no_leaks`: a tiny on-disk fixture. A Kaggle image whose SHA equals a test image is absent from train.
- [ ] **Step 2: Run the tests; they fail.**
- [ ] **Step 3: Implement.** Leakage checks run in the CLI and raise on failure:
  - train SHA ∩ test SHA = ∅
  - no `container_ids` value crosses splits
  - no train logo group whose barcode is in `test_barcodes`
- [ ] **Step 4: Run the tests; they pass.** Then run the full suite: `.venv/Scripts/python.exe -m unittest discover -s tests` and `node --test tests/*.js`. Both must pass.
- [ ] **Step 5: Build both variants.** Check that the reports show identical val/test counts to `container-drive-v1` (val 16 images, test 35 images), and that gdino-train ⊃ base-train.
- [ ] **Step 6: Commit.**

### Task 6: Per-class scoring

**Files:**
- Modify: `scripts/evaluate_container_scanner.py`
- Test: `tests/test_evaluate_container_scanner.py` (new)

**Interfaces:**
- Produces: `match_image(truths: list[tuple[str, list[float]]], detections: list[dict]) -> dict`, returning `{"correct_by_class": {cls: n}, "truth_by_class": {cls: n}, "correct": n, "extra": n}`. `evaluate()` uses it and adds totals `correct_by_class` and `truth_by_class` (keys `plastic_bottle`, `metal_can`).

- [ ] **Step 1: Failing test `test_match_image_counts_per_class`.** One can truth and one bottle truth. The detections are a can at IoU 0.8 and a bottle box over the can at IoU 0.9. Result: can correct 1, bottle correct 0, extra 1.
- [ ] **Step 2: Run; it fails. Step 3: Refactor** the existing matching loop into `match_image`; the behaviour is unchanged. **Step 4: Run; it passes.**
- [ ] **Step 5: Commit.**

### Task 7: Train, evaluate, write up

**Files:**
- Create: `scripts/compare_gdino_runs.py`
- Create: `docs/experiments/grounding-dino-yolo-retrain.md`

**Interfaces:**
- Consumes: `bcrs-train` (`--data --model --epochs --imgsz --batch --device --workers --seed --patience --project --name`) and `evaluate()` from Task 6.
- Produces: `runs/detect/drive-v2-<variant>-seed<seed>` for variants base/gdino × seeds 3001–3003. `compare_gdino_runs.py` prints and writes `runs/detect/gdino-comparison.json`. It holds per-run can/bottle hits, extra boxes and Ultralytics test mAP50 per class (`YOLO(w).val(data=..., split="test")`). It also holds the median per variant, the reference rows for pilot50 and `container-drive-v1-seed3001`, and `"pass": bool` under the Global Constraints rule.

- [ ] **Step 1: Train the 6 runs** with the recipe in Global Constraints, in the background. Run them one at a time (8 GB GPU). Run the base runs first.
- [ ] **Step 2: Compare.** Run `compare_gdino_runs.py`. It must contain all 6 runs plus the 2 references.
- [ ] **Step 3: Write the experiment note.** Include:
  - the data counts and drops from the build reports
  - the comparison table
  - pass/fail
  - the caveats: pilot50 saw 10 test photos; the Kaggle product-overlap risk; test photos are phone photos, not webcam frames
- [ ] **Step 4: Commit** the script and the note.
- [ ] **Step 5: Hand-off.** Do **not** change the scanner's default weights. Report the result to the user. If it passed, offer a live scanner check with `--weights` set to the best gdino run.
