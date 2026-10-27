# Barcode-first Verdict Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give every scanned container a machine-style verdict (Accepted / Rejected: type does not match barcode / Not accepted, try again) and fill the product list from the team's photos.

**Architecture:** A pure JS module `verdict.js` decides the verdict from a track plus the existing checklist; `container-tracks.js` gains per-code barcode boxes; `detector.js` shows the verdict on cards, batch records and the scan export. Separately, a Python script drafts product-list entries from decoded photos for the user to check, and a merge script writes accepted entries into `product_catalog.json`.

**Tech Stack:** Plain browser JS (CommonJS export guard, `node --test`), Python 3 (`unittest`, Pillow, `zxing-cpp`).

**Spec:** `docs/superpowers/specs/2026-10-28-barcode-verdict-design.md`

## Global Constraints

- Branch `testing`. Do not merge or push without the user's say-so.
- Verdict values exactly: `accepted`, `rejected`, `try_again`. UI copy: "Accepted", "Rejected: type does not match barcode", "Not accepted, try again".
- Camera contradicts the listed type (live): over `t.typeVotes` (last 9), ≥ 6 votes are the other type with score ≥ 0.5 **and** those votes' mean score ≥ 0.8. Single photo: best detection is the other type with score ≥ 0.8.
- Mark counts only with confidence ≥ 0.75, within one barcode short side (pixels, edge to edge) of the confirmed code's box, both seen within 1500 ms.
- Accepted also needs: no checklist `fail`/`warn`, damage not `heavy`.
- Unknown barcode → `try_again`. Never accept from the camera alone.
- Export: `schema_version: 3`, `official_refund_decision: false`, per-item `verdict`.
- Catalog entries keep `verification: "photo_checked"`; only user-accepted drafts are merged.
- Test commands: `node --test tests/*.js`; `python -m unittest discover -s tests -p "test_*.py"` (tests/ is not a package; never `-m unittest tests.x`).

## Review Focus

1. Two containers in view, barcode read on one, mark on the other → neither may be accepted (mark must be near *that item's* confirmed code). Test in Task 2.
2. Mark seen long ago, barcode read now (item moved) → not accepted. Test in Task 2 (1500 ms rule).
3. Votes flip-flop (5 other / 4 listed) → not rejected, still eligible to accept. Test in Task 2.
4. Product listed but checklist Volume `fail` (e.g. 5000 ml) → try_again, not accepted. Test in Task 2.
5. A barcode in two draft groups with different types → draft marked `conflict`, never auto-merged. Test in Task 4.

---

### Task 1: Per-code barcode boxes on tracks

**Files:**
- Modify: `src/bcrs_vision/detector_web/container-tracks.js` (`applyDetail`, track constructor)
- Test: `tests/test_container_tracks.js`

**Interfaces:**
- Produces: `t.codeBoxes: Map<string, {box:number[4], at:number}>`, key `"<type>: <value>"` (same key as `t.codes`), latest read wins.

- [ ] **Step 1: Write the failing test** `codeBoxes keeps the latest box per decoded code`: create tracks with the existing `frame`/`decoded` helpers, apply `decoded('111',[.1,.5,.15,.55])` at time 100 then `decoded('111',[.12,.5,.17,.55])` at 200; assert `t.codeBoxes.get('EAN_13: 111')` deep-equals `{box:[.12,.5,.17,.55],at:200}`. A code without `frame_box` adds no entry.
- [ ] **Step 2: Run** `node --test tests/test_container_tracks.js` — Expected: FAIL (`codeBoxes` undefined).
- [ ] **Step 3: Implement** — init `codeBoxes:new Map()` where tracks are created; in `applyDetail`, for each `associated` barcode with `value` and `frame_box`, `t.codeBoxes.set(key,{box:[...frame_box],at:now})`.
- [ ] **Step 4: Run** `node --test tests/*.js` — Expected: all pass.
- [ ] **Step 5: Commit** `feat: keep latest barcode box per code on each track`.

### Task 2: Verdict module

**Files:**
- Create: `src/bcrs_vision/detector_web/verdict.js`
- Test: `tests/test_verdict.js`

**Interfaces:**
- Consumes: `trackProduct(t, still)` from `container-tracks.js` (require it in Node; global in the browser); `t.typeVotes`, `t.mark` (`{confidence, frame_box, seenAt}`), `t.codeBoxes`.
- Produces:
  - `cameraContradicts(t, listedType, {still}) -> boolean`
  - `markNextToBarcode(mark, code, frameSize:[w,h]) -> boolean` where `code = {box, at}`
  - `containerVerdict(t, {still, markAvailable, frameSize, checks, damage}) -> {verdict, reason, listedType, cameraType}` — `listedType` is the product's `container_class` or null; `cameraType` is `t.type` or null.
  - Module export guard like the other files; browser global functions.

Rule order (first match wins): no confirmed code / conflict → try_again "barcode not read"; code not in list → try_again "barcode not in the product list"; camera contradicts → **rejected** "barcode says <listed>, camera sees <other>"; mark check off → try_again "mark check is off"; no qualifying mark next to the code → try_again "BCRS mark not seen next to the barcode"; any check `fail`/`warn` or heavy damage → try_again naming the first such check; else accepted. (Rejection is checked before the mark so a swapped label is rejected even with no mark.)

- [ ] **Step 1: Write failing tests** (build plain track objects; frame 1000×1000 unless stated):
  - `accepts listed code with mark next to barcode` → `accepted`.
  - `unknown barcode is try_again even if camera is sure` (no product, 9 bottle votes at .95) → `try_again`.
  - `no barcode read is try_again`.
  - `rejects when 6 of 9 votes are the other type at mean >= 0.8` (listed can, 6 bottle votes .85 + 3 can .6) → `rejected`, reason contains "camera sees".
  - `does not reject at 5 of 9` and `does not reject at 6 votes with mean 0.75` → not `rejected`.
  - `single photo rejects at other-type score 0.8`, `not at 0.79`.
  - `mark far from barcode is try_again` (gap > short side) and `mark within one short side passes` — include a non-square frame (1920×1080) case where normalised distance alone would give the wrong answer.
  - `mark on another item's barcode does not count` (mark box on the far side of the frame).
  - `mark seen 1600 ms apart from barcode is try_again`; `1400 ms passes`.
  - `mark below 0.75 does not count`.
  - `mark check off is try_again with reason "mark check is off"`.
  - `volume fail or crushed warn is try_again`; `heavy damage is try_again`.
- [ ] **Step 2: Run** `node --test tests/test_verdict.js` — Expected: FAIL (module not found).
- [ ] **Step 3: Implement** the three functions in `verdict.js`. Gap = max(0, horizontal gap px, vertical gap px) between boxes (0 if overlapping); short side = min(barcode width px, height px).
- [ ] **Step 4: Run** `node --test tests/*.js` — Expected: all pass.
- [ ] **Step 5: Commit** `feat: BCRS-style container verdict`.

### Task 3: Show the verdict (cards, batch, export)

**Files:**
- Modify: `src/bcrs_vision/detector_web/detector.js` (`updateCard`, `createCard`, `addToBatch`, `exportScan`), `src/bcrs_vision/detector_web/index.html` (script tag, before `detector.js`), `src/bcrs_vision/detector_app.py` (static route `"/verdict.js"` beside `/container-tracks.js` ~line 923), styles where card styles live.
- Test: `tests/test_detector_web.js` (and the Python test that covers static routes, if one exists — grep `container-tracks.js` in `tests/`).

**Interfaces:**
- Consumes: `containerVerdict` from Task 2; frame size from `sourceSize(source)` of the current source (keep the last size in a module variable when frames are processed).
- Produces: card headline element with `data-verdict`; batch record field `verdict`; export items field `verdict`, top-level `official_refund_decision:false`, `schema_version:3`; on-screen note "No weight or emptiness check. Product list is from team photos, not the official BCRS registry."

- [ ] **Step 1: Write failing tests** — following how `test_detector_web.js` already inspects `detector.js`/`index.html`: assert `index.html` loads `/verdict.js` before `/detector.js`; the static route serves `/verdict.js`; `exportScan` source includes `official_refund_decision:false` and `schema_version:3`; the limitation note text is present.
- [ ] **Step 2: Run** `node --test tests/*.js` and the Python suite — Expected: the new tests FAIL.
- [ ] **Step 3: Implement** — compute the verdict in `updateCard` and `addToBatch` from the same `checks`/`damage` already computed there; headline shows the copy from Global Constraints plus the reason; on `rejected` the title shows both types. Add the route, script tag, note, and export fields.
- [ ] **Step 4: Run** both suites — Expected: all pass. Then start the app (`run` skill or `.claude/launch.json`) and confirm in the browser pane that a card shows a verdict and the export downloads with `schema_version: 3`.
- [ ] **Step 5: Commit** `feat: show container verdict on cards, batch and export`.

### Task 4: Draft the product list from team photos

**Files:**
- Create: `scripts/draft_product_catalog.py`
- Test: `tests/test_draft_product_catalog.py`
- Output (git-ignored data): `data/annotations/catalog-drafts.jsonl`, `data/annotations/catalog-drafts.html`

**Interfaces:**
- Consumes: `read_barcode(image) -> str | None` from `scripts/seed_drive_annotation_queue.py` (single digit-only code or None); `bcrs_vision.grounding_labels.upright(path)`; queues `data/annotations/logo-closeups-queue.jsonl` and `drive-2026-10-26-queue.jsonl` (fields `image_path` relative to `data/`, `class_name`, `status` — use `status == "checked"`), `container-drive-v1.jsonl` (`image_path`, `objects[].class_name`, `review_status`).
- Produces:
  - `group_by_barcode(reads: list[dict]) -> dict[str, dict]` — input rows `{barcode, image_path, reviewed_class|None}`; output per barcode `{barcode, evidence_images:[≤4 paths], reviewed_classes:sorted set, container_class: the single reviewed class or None, status: "conflict" if >1 reviewed class else "draft", name:None, volume_ml:None}`.
  - CLI writes the JSONL (one line per barcode, sorted) and an HTML sheet: per barcode the code, proposed fields, and evidence thumbnails (relative `<img>` paths).
  - Skips barcodes already in `product_catalog.json`.

- [ ] **Step 1: Write failing tests** — `group_by_barcode` merges two photos of one code; caps evidence at 4; marks two different reviewed classes as `conflict` with `container_class None`; unreviewed-only gives `container_class None`, status `draft`; codes outside 8–14 digits are dropped.
- [ ] **Step 2: Run** `python -m unittest discover -s tests -p "test_draft_product_catalog.py"` — Expected: FAIL (module missing).
- [ ] **Step 3: Implement** `group_by_barcode` and the CLI (`--out-dir data/annotations`). Decode every .jpg/.jpeg under `data/interim/drive-2026-10-26/` (upright first); attach reviewed class from the queues by `image_path`.
- [ ] **Step 4: Run** the full Python suite — Expected: all pass. Run the CLI; Expected: prints counts (photos read, barcodes found, conflicts).
- [ ] **Step 5: Commit** script and test only: `feat: draft product list from decoded team photos`.

### Task 5: Fill drafts, user check, merge

**Files:**
- Create: `scripts/merge_catalog_drafts.py`
- Test: `tests/test_merge_catalog_drafts.py`
- Modify: `src/bcrs_vision/product_catalog.json` (after the user's check only)

**Interfaces:**
- Consumes: drafts JSONL from Task 4, each line edited to include `name`, `volume_ml`, `container_class`, and a user field `decision` ∈ {`accept`, `fix`, `reject`} (`fix` means the user edited fields and accepts them).
- Produces: `merge(drafts, catalog) -> catalog` adding `accept`/`fix` drafts as `{barcode,name,volume_ml,container_class,verification:"photo_checked",evidence_images}`; refuses (raises `ValueError` naming the barcode) a draft with missing fields, `status=="conflict"` without a `container_class`, or a barcode already in the catalog with different fields. Output must pass `load_product_catalog`.

- [ ] **Step 1: Write failing tests** — accepted draft added; rejected or undecided skipped; missing volume raises; result round-trips through `load_product_catalog` (write to a temp file).
- [ ] **Step 2: Run** the new test — Expected: FAIL.
- [ ] **Step 3: Implement** `merge` and a CLI `--drafts --catalog` (writes sorted by barcode, 2-space indent, matching the current file).
- [ ] **Step 4: Run** full suite — Expected: pass. Commit `feat: merge user-checked catalog drafts`.
- [ ] **Step 5: Agent fills drafts** — for each draft, open its evidence photos (Read tool), fill `name`, `volume_ml`, and `container_class` if missing; leave `decision` empty. Put unreadable ones' `name` as `null` with a note.
- [ ] **Step 6: STOP for the user's check** — give the user the HTML sheet path; they set `decision` per line. Do not merge before this.
- [ ] **Step 7: Merge and commit** — run the merge CLI, run both suites, commit `data: product list from team photos (user-checked)` with only `product_catalog.json`.
