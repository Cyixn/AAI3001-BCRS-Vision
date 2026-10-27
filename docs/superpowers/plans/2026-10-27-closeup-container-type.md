# Close-up Bottle/Can Classifier Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** When a container is held 5–7 cm from the webcam, the scanner shows "Plastic bottle" or "Metal can" with a calibrated probability of at least 80%.

**Architecture:** A small torchvision image classifier (`plastic_bottle` / `metal_can` / `other`) is trained on reviewed photo boxes turned into simulated webcam close-ups. The scanner sends the centre of each sampled live frame to a new opt-in endpoint. The browser averages about 2 seconds of probabilities before it shows a type. A separate script scores recorded check clips against the pass condition.

**Tech Stack:** Python 3.11, PyTorch + torchvision (already in `train` extra), Pillow, OpenCV, `unittest`; browser JS with `node:test`.

**Spec:** `docs/superpowers/specs/2026-10-27-closeup-container-type-design.md`

## Global Constraints

- Pass condition: on every check clip the correct class reaches **≥ 0.80** within the first **5 seconds**, and the wrong class never reaches 0.80 on any clip.
- Displayed number = calibrated model probability. No rescaling, no floors.
- Nothing under `data/check/` is ever read by training or augmentation code.
- Photo test split is reported once, at the end. Model selection and temperature use grouped cross-validation over train + val, folds by product group.
- `pending` queue boxes are never used. Only `checked`.
- Without `--closeup-weights` the scanner behaves exactly as today.
- Classifier runs at most at the scanner's existing analysis rate (one call per analysed live frame, never two in flight).
- No new dependencies for Candidate A. DINOv2 (Candidate B) only if A fails the pass condition.
- Hardware: RTX 5060 8 GB; training default `--device cuda`.
- Tests: `python -m unittest discover -s tests -v` and `node --test tests/`.

## Review Focus

1. **Same product in two groups.** A `time_burst` group and a `barcode` group can be the same physical can. Expected: an image whose SHA-256 appears in test is dropped from train/val. Test in Task 1.
2. **Face, hand or empty frame.** Expected: no type is shown. `other` must never become a displayed label, and a frame where `other` wins adds no type evidence. Tests in Tasks 4 and 6.
3. **Portrait vs landscape camera.** Expected: centre crop is a square of 0.70 × the shorter side, centred, for both orientations. Test in Task 4.
4. **Camera paused or restarted.** Expected: samples older than the 2 s window are dropped, so a stale "Metal can" disappears. Test in Task 6.
5. **Check clip leakage.** Expected: dataset build raises if any input path resolves under `data/check/`. Test in Task 1.

## User steps (not code)

- **U1 — review pending Drive boxes** (spec §2a, about 1 hour). Can run while Tasks 2–7 are built. Task 1's *build run* (Step 6) waits for it; partial review is fine.
  `.venv\Scripts\python.exe -m bcrs_vision.annotation_workbench data/annotations/drive-2026-10-26-queue.jsonl --images-root data --port 8767`
- **U2 — record check clips** (spec §1, about 30 minutes). Needed before Task 8. Files: `data/check/webcam-closeup/<metal_can|plastic_bottle>__<product>.<ext>`, about 10 s each, 5–7 cm, slowly rotated. Several cans + 2–3 bottles.

---

### Task 1: Close-up dataset manifest

**Files:**
- Create: `src/bcrs_vision/closeup_data.py`
- Create: `scripts/build_closeup_dataset.py`
- Test: `tests/test_closeup_data.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class BoxRecord: image_path: str; bbox_xyxy: tuple[float,float,float,float]; label: str; group: str; split: str; source: str; sha256: str` (`split` ∈ `"trainval"`, `"test"`; `label` ∈ `CLASSES` from Task 4).
  - `load_box_records(v1_path: Path, queue_path: Path, c04_path: Path, images_root: Path) -> list[BoxRecord]`
  - `background_records(records: list[BoxRecord], images_root: Path, per_image: int = 1, seed: int = 3001) -> list[BoxRecord]` — crops that do not overlap any container box, label `"other"`, same split and group as their photo, trainval only. These photos already contain hands, faces and room backgrounds, so no public face or hand set is added (my call; revisit only if Task 8 shows faces read as containers).
  - `fold_of(group: str, folds: int = 5) -> int` — stable (SHA-256 of group name, mod folds).
  - Manifest file `data/processed/closeup-v1/manifest.json`: `{"records": [asdict(BoxRecord)...], "counts": {...}}`.

Sources and rules (from spec §2 and the data as of 2026-10-27):
- `container-drive-v1.jsonl`: every object in records with `review_status == "reviewed"`. Group = `container_ids[0]`. Split `test` stays `test`; `train` and `val` become `trainval`.
- `drive-2026-10-26-queue.jsonl`: only `status == "checked"`. Group = `group` field. Skip if the image path is already in v1.
- `c04-next-draft.jsonl`: only `status == "checked"`. Group = `group` field. Skip if the image path is already in v1. (The deposit-mark close-up files carry no container class, so they are not used. This is my call.)
- A queue or C04 group that equals a v1 test `container_id` (e.g. `C04-SenchaGreen`, `C02-t019`, `bc-9551022471336`) goes to `test`; every other new group goes to `trainval`.
- Any trainval record whose image `sha256` also appears in test is dropped.
- Any path resolving under `data/check/` raises `ValueError("check clips must never be used for training")`.

- [ ] **Step 1: Write failing tests** with tiny JSONL fixtures in a temp dir plus 32×32 PNGs:
  - `test_pending_boxes_are_never_loaded`: a queue row with `status: "pending"` → absent from result.
  - `test_new_group_matching_test_container_goes_to_test`: queue row with `group: "C04-Vida"`, v1 test record has `container_ids: ["C04-Vida"]` → that record has `split == "test"`.
  - `test_duplicate_image_in_test_is_dropped_from_trainval`: same image bytes under two paths, one test, one trainval → only the test copy remains.
  - `test_check_folder_paths_are_rejected`: a record with path `check/webcam-closeup/x.jpg` → `ValueError`.
  - `test_fold_of_is_stable_and_in_range`: `fold_of("C01-001") == fold_of("C01-001")` and `0 <= fold_of(g) < 5` for 50 names.
  - `test_background_crops_do_not_overlap_boxes`: IoU with every container box in the photo is 0.
- [ ] **Step 2:** `python -m unittest tests.test_closeup_data -v` → FAIL (module missing).
- [ ] **Step 3:** Implement the functions above in `src/bcrs_vision/closeup_data.py`.
- [ ] **Step 4:** Same command → PASS.
- [ ] **Step 5:** Implement `scripts/build_closeup_dataset.py` (args `--images-root data`, `--output data/processed/closeup-v1`). It prints and writes counts: boxes and **distinct groups** per split × class.
- [ ] **Step 6 (after U1):** run `python scripts/build_closeup_dataset.py`. Copy the counts table into the experiment note (Task 8) before any training.
- [ ] **Step 7:** Commit `closeup_data.py`, script, tests.

### Task 2: Simulated webcam close-up augmentation

**Files:**
- Modify: `src/bcrs_vision/closeup_data.py`
- Test: `tests/test_closeup_data.py`

**Interfaces:**
- Produces: `simulate_closeup(image: PIL.Image.Image, bbox_xyxy: tuple, rng: random.Random, size: int = 224) -> PIL.Image.Image`

Pipeline, in order (spec §3):
1. Random crop inside the box covering 30–100% of the box area. Aspect ratio 0.5–2.0. It may touch any box edge.
2. Any rotation, 0–360°, with reflect fill.
3. Either a Gaussian defocus blur (radius 0–3 px at 224) or a linear motion blur (length 0–15 px), each with probability 0.5.
4. Downscale by 0.25–1.0 then upscale back, JPEG quality 30–90, Gaussian noise σ 0–8.
5. Brightness ±30%, contrast ±30%, per-channel white-balance gain 0.85–1.15, hue ±0.03.
6. Resize to `size × size`.

Strengths are starting values; the builder may tune them through cross-validation only.

- [ ] **Step 1: Write failing tests:**
  - `test_simulate_closeup_output_size`: returns `(224, 224)` RGB.
  - `test_simulate_closeup_is_deterministic_for_seed`: two calls with `random.Random(7)` give identical bytes.
  - `test_simulate_closeup_stays_inside_box`: image red outside the box and blue inside, with colour and noise steps disabled through a `colour=False` keyword → mean red channel < 10.
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement with Pillow + NumPy (OpenCV for motion blur is fine; it is already a dependency).
- [ ] **Step 4:** Run → PASS.
- [ ] **Step 5:** Commit.

### Task 3: Public bottle/can data index (train-only)

**Files:**
- Create: `scripts/index_public_closeup.py`
- Test: `tests/test_closeup_data.py`

**Interfaces:**
- Produces: `index_drinking_waste(root: Path) -> dict` (written to `data/external/drinking-waste/manifest.json`): `{"source", "license", "records": [{"path", "label", "sha256", "split": "train"}]}`.
- Mapping: folder `AluCan` → `metal_can`, `PET` → `plastic_bottle`. `Glass` and `HDPEM` are skipped.

The download is manual: Kaggle needs a login, which the builder must not create. The builder checks the dataset licence on its Kaggle page. If the licence does not allow use, the builder records that in the experiment note, finds another permissively licensed set, and adapts only the folder mapping. Every public record is train-only and never enters a CV validation fold.

- [ ] **Step 1: Write failing tests:** `test_public_mapping_drops_glass_and_hdpe`, `test_public_records_are_train_only`.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** Run → PASS.
- [ ] **Step 5:** Ask the user to download the dataset into `data/external/drinking-waste/` (an ignored path). Run the indexer and record the licence in the manifest.
- [ ] **Step 6:** Commit.

### Task 4: Classifier module

**Files:**
- Create: `src/bcrs_vision/closeup_type.py`
- Test: `tests/test_closeup_type.py`

**Interfaces:**
- Produces:
  - `CLASSES = ("plastic_bottle", "metal_can", "other")`, `INPUT_SIZE = 224`, `CENTRE_FRACTION = 0.70`, `THRESHOLD = 0.80`
  - `closeup_transform()` — ToTensor + ImageNet normalise (input already 224²).
  - `closeup_model(backbone: str = "mobilenet_v3_large", pretrained: bool = False) -> nn.Module` — supports `"mobilenet_v3_large"` and `"efficientnet_b0"`, final layer replaced by `len(CLASSES)` outputs.
  - `centre_crop(image: PIL.Image.Image, fraction: float = CENTRE_FRACTION) -> PIL.Image.Image` — square, side = `round(fraction * min(w, h))`, centred, resized to `INPUT_SIZE`.
  - `fit_temperature(logits: Tensor, targets: Tensor, grid=(0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3)) -> float` — grid value minimising cross-entropy.
  - `class CloseupType: __init__(self, weights: Path)`; `predict(self, image_bytes: bytes) -> dict` returning `{"probabilities": {cls: p}, "label": "plastic_bottle"|"metal_can"|"unclear", "confidence": float, "model": str, "inference_ms": float}`. `label` is the winning class only if it is bottle or can **and** p ≥ threshold; `other` or below threshold → `"unclear"`.
  - Checkpoint keys: `kind: "closeup_type"`, `classes`, `backbone`, `state_dict`, `temperature`, `threshold`, `input_size`, `centre_fraction`. Loader raises `ValueError` if `kind` or `classes` mismatch.

Follow `condition_preview.py` for image loading, the 50 MP limit, the thread lock and `inference_mode`.

- [ ] **Step 1: Write failing tests** (stub model via `__new__`, as in `tests/test_condition_preview.py`):
  - `test_centre_crop_landscape_and_portrait`: 400×250 → crop box `(112.5±1, 37.5±1, 287.5±1, 212.5±1)` before resize; 250×400 → `(37.5±1, 112.5±1, ...)`; output `(224, 224)`.
  - `test_probabilities_are_temperature_softmax`: logits `[2, 0, 0]`, temperature 2 → `probabilities["plastic_bottle"] ≈ 0.5761` (places=4).
  - `test_other_never_becomes_label`: logits `[0, 0, 9]` → `label == "unclear"`.
  - `test_below_threshold_is_unclear`: logits `[1, 0.9, -5]` → `"unclear"`.
  - `test_fit_temperature_prefers_softer_for_overconfident`: wrong-but-confident logits → returns > 1.
  - `test_wrong_checkpoint_kind_rejected`: save `{"kind": "condition"}` to a temp file → `ValueError`.
- [ ] **Step 2:** `python -m unittest tests.test_closeup_type -v` → FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run → PASS.
- [ ] **Step 5:** Commit.

### Task 5: Training with grouped cross-validation

**Files:**
- Create: `scripts/train_closeup_type.py`
- Modify: `src/bcrs_vision/closeup_data.py` (dataset class)
- Test: `tests/test_closeup_data.py`

**Interfaces:**
- Consumes: `BoxRecord`, `fold_of`, `simulate_closeup`, public manifest, `closeup_model`, `fit_temperature`, `CLASSES`.
- Produces:
  - `class CloseupDataset(torch.utils.data.Dataset)`: `__init__(self, records, images_root, training: bool, seed: int = 3001)`. Training mode gives a fresh random close-up each call. Eval mode is deterministic, seeded per record index (spec §2b).
  - `runs/closeup/<name>/best.pt` (Task 4 checkpoint format) and `metrics.json`.

Procedure:
1. Trainval photo + background records go into 5 folds via `fold_of(group)`. Public records are added to the training side of every fold only.
2. For each candidate setting (backbone ∈ {mobilenet_v3_large, efficientnet_b0}; epochs ∈ {10, 20}), train on 4 folds and collect logits on the held-out fold. Use a class-balanced `WeightedRandomSampler`, AdamW lr 5e-4, label smoothing 0.05, seed 3001.
3. Pick the setting with the highest mean **balanced accuracy over bottle/can** across folds.
4. Fit the temperature on the pooled out-of-fold logits of the chosen setting.
5. Retrain the chosen setting on all trainval data and save it with that temperature and threshold 0.80.
6. Evaluate the photo test split **once**, with deterministic close-up simulation and the raw centre crop of each box, and write both to `metrics.json` with per-fold scores, split counts, the public licence and the seed.

- [ ] **Step 1: Write failing tests:**
  - `test_eval_dataset_is_deterministic`: same index twice → identical tensor.
  - `test_public_records_never_in_validation_fold`: a helper `split_fold(records, public, k) -> (train, val)` puts no `source == "public"` record in `val`.
  - `test_fold_split_keeps_groups_together`: no group appears in both `train` and `val`.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement `split_fold` and `CloseupDataset` in `closeup_data.py`, plus the script. **Step 4:** Run → PASS.
- [ ] **Step 5:** Smoke run: `python scripts/train_closeup_type.py --epochs 1 --folds 2 --output runs/closeup/smoke` → writes `best.pt` and `metrics.json` without error.
- [ ] **Step 6:** Full run: `python scripts/train_closeup_type.py --output runs/closeup/closeup-v1`. Roughly 30–60 minutes on the RTX 5060.
- [ ] **Step 7:** Commit code and tests. Weights stay local, like other runs, unless the user asks.

### Task 6: Scanner endpoint and browser rolling average

**Files:**
- Modify: `src/bcrs_vision/detector_app.py` (`make_handler` near lines 909–975, `main` near 1067–1085)
- Create: `src/bcrs_vision/detector_web/closeup-rolling.js`
- Modify: `src/bcrs_vision/detector_web/detector.js` (`detectLive`, near line 129), `src/bcrs_vision/detector_web/index.html` (script tag near line 144 plus one readout element)
- Test: `tests/test_detector_app.py`, `tests/test_closeup_rolling.js`

**Interfaces:**
- Consumes: `CloseupType.predict(image_bytes) -> dict`.
- Produces:
  - CLI flag `--closeup-weights PATH`. `make_handler(..., closeup_type=None)`. Route `POST /api/closeup-type` returns `closeup_type.predict(bytes)`, or 400 `"Close-up type model is not loaded"` when absent. Health gains `"experimental_closeup_available": bool`. Asset route `/closeup-rolling.js`.
  - JS `rollingCloseupType(history, observation, nowMs, windowMs = 2000, threshold = 0.8) -> {history, label, confidence}`. `observation = {probabilities, at}`. The history is filtered to `nowMs - at <= windowMs`. Mean probability per class; `label` = bottle or can whose mean ≥ threshold, else `null`; `confidence` = that mean or `null`. Exported via `module.exports` like `live-boxes.js`.
  - Display: while `label` is non-null, the readout shows `Plastic bottle 87%` / `Metal can 91%` (rounded mean). Otherwise the existing neutral wording stays.
  - Rate: in `detectLive`, after the `/api/detect` result, post the **same** blob to `/api/closeup-type` only if `closeupAvailable` and no close-up request is pending. Do not await it before scheduling the next detect.

- [ ] **Step 1: Write failing Python tests** mirroring `test_condition_route_is_independent_from_detector_and_opt_in`:
  - `test_closeup_route_absent_without_weights` → 400 and health `experimental_closeup_available` false.
  - `test_closeup_route_returns_model_output` with a stub `predict`.
- [ ] **Step 2: Write failing JS tests** in `tests/test_closeup_rolling.js`:
  - `three 0.9 can samples → label metal_can, confidence 0.9`
  - `samples older than 2000 ms are dropped`: can samples at t=0, query at t=2500 with a bottle sample → can gone.
  - `other-dominated frames show no label`: `{other: 0.95}` ×3 → `label null`.
  - `mean below 0.8 shows no label`: can 0.85, 0.7 → `null`.
- [ ] **Step 3:** Run `python -m unittest tests.test_detector_app -v` and `node --test tests/test_closeup_rolling.js` → FAIL.
- [ ] **Step 4:** Implement.
- [ ] **Step 5:** Run both again → PASS. Then run the full suites; existing tests must still pass. Unchanged behaviour without the flag is covered by the existing detector tests.
- [ ] **Step 6:** Commit.

### Task 7: Check-clip evaluation script

**Files:**
- Create: `scripts/evaluate_closeup_clips.py`
- Modify: `src/bcrs_vision/closeup_type.py` (pure helpers)
- Test: `tests/test_closeup_type.py`

**Interfaces:**
- Consumes: `CloseupType`, `centre_crop`.
- Produces:
  - `rolling_mean(samples: list[tuple[float, dict]], now_s: float, window_s: float = 2.0) -> dict[str, float]` — same rule as the JS helper.
  - `clip_result(timeline: list[tuple[float, dict]], true_class: str, threshold: float = 0.8, deadline_s: float = 5.0) -> dict` — keys `time_to_correct_s` (first time the rolling correct mean ≥ threshold, or `None`), `peak_correct`, `wrong_reached` (bool, over the whole clip), `passed` (`time_to_correct_s is not None and time_to_correct_s <= deadline_s and not wrong_reached`).
  - `parse_clip_name(path: Path) -> tuple[str, str]` — `metal_can__coke.mp4` → `("metal_can", "coke")`; any other prefix raises `ValueError`.
  - CLI: `--clips data/check/webcam-closeup --weights runs/closeup/closeup-v1/best.pt --rate 7`. Samples frames with `cv2.VideoCapture` at `--rate` Hz (the scanner's measured analysis rate, about 7 per second), JPEG-encodes each frame and calls `predict`. Prints a per-clip table plus overall PASS/FAIL. Refuses to run unless the clips include at least one `plastic_bottle` and one `metal_can` (spec anti-goal).

- [ ] **Step 1: Write failing tests:**
  - `test_parse_clip_name_valid_and_invalid`.
  - `test_clip_passes_when_correct_reaches_threshold_by_5s`.
  - `test_clip_fails_if_wrong_class_ever_reaches_threshold` (correct reached at 1 s, wrong reached at 8 s → `passed False`).
  - `test_clip_fails_if_correct_after_deadline` (first reached at 5.5 s).
  - `test_python_and_js_rolling_agree`: the same fixture numbers as the JS test give the same mean (both test files hard-code the same fixture).
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** Run → PASS.
- [ ] **Step 5:** Commit.

### Task 8: Live check on the clips and the experiment note

**Files:**
- Create: `docs/experiments/closeup-type-2026-10-27.md` (from `docs/templates/experiment-record.md`)
- Modify: `docs/detector-app.md` (one section on `--closeup-weights`)

- [ ] **Step 1 (after U2):** `python scripts/evaluate_closeup_clips.py --weights runs/closeup/closeup-v1/best.pt`. Run it **once** for the selected model.
- [ ] **Step 2:** Write the note with: the Task 1 counts table, the public licence, the CV table, the temperature, photo-test metrics, and the per-clip table with pass/fail. Record failures as they are.
- [ ] **Step 3:** If FAIL: stop and report to the user before Candidate B. Candidate B = frozen DINOv2-small with a linear head, which adds a dependency (spec §4). It is a new task the user approves first.
- [ ] **Step 4:** If PASS: document the run command in `docs/detector-app.md`:
  `python -m bcrs_vision.detector_app --weights runs/detect/pilot50-yolo26n-seed3001/weights/best.pt --closeup-weights runs/closeup/closeup-v1/best.pt`
- [ ] **Step 5:** Commit the docs.
