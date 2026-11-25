# Mid-trimester check-in demo — 8 October 2026

> **History.** This is a dated planning record, kept as written. For the final system see [System architecture](architecture.md) and the [documentation index](README.md).

## Honest demo claim

This is a **working local prototype for one container at a time**. It detects likely
plastic bottles or metal cans, attempts to decode a 1-D barcode, and can show
**unverified** BCRS mark detections in the camera view and checklist. It cannot yet make a
fully automatic eligibility decision. Empty/intact state and printed volume on
unknown products require human inspection; the final BCRS decision belongs to
the reverse vending machine.

The Week 6 check-in is a live-demo hurdle with slides; the roadmap places the
final repository, poster, and live demo at Week 13. Confirm the exact brief in
xSITe rather than treating this run sheet as the official rubric.

## Five-minute sequence

1. Open the local scanner at <http://127.0.0.1:8768/> and show its ready status.
2. Use one physical bottle and show the green bottle box while rotating it.
   Pause at the barcode; explain that solid amber indicates a decoded number,
   while dashed amber indicates located bars awaiting decoding.
3. If the camera cannot read it promptly, choose the prepared
   `data/demo-checkin-2026-10-08/02-heldout-bottle-barcode.jpg`. In the earlier recorded
   scanner check this image produced one plastic-bottle box (0.77 confidence)
   and barcode `8888196184733`. This product group was held out of the recent
   C04 training trial, though the scanner still uses the earlier pilot model.
4. Show the purple mark outline and **BCRS mark** checklist row on the same
   image. The earlier recorded check produced one candidate (0.85 confidence).
   Say clearly that the tick reports model detection, not an official refund decision.
5. Explain the gap: unknown-product volume, emptiness, and damage are not
   automated. The human-assisted form has been removed.
6. End with the measured limitations and the next experiment: review existing
   front/wide images, strengthen can and lookalike-negative examples, preserve
   product-held-out testing, and promote models only after better results.

## Backup images (local, Git-ignored)

These outcomes were recorded before the later scanner and mark-input changes.
They are historical examples, not a fresh verification of the current build.

| File under `data/demo-checkin-2026-10-08/` | Purpose | Earlier recorded result |
| --- | --- | --- |
| `01-known-bottle-barcode.jpg` | Known catalog bottle and barcode | bottle 0.81; barcode decoded; 1.5 L team-photo match; mark preview gives **three** candidate boxes, so do not present it as reliable mark localization |
| `02-heldout-bottle-barcode.jpg` | Stronger scanner walkthrough | bottle 0.77; barcode decoded; one possible mark 0.85; no catalog volume |
| `03-mark-found.jpg` | Mark-model success example | one candidate 0.97 on a positive held-out photo |
| `04-mark-missed.jpg` | Candid failure example: gold mark on white can | **zero** candidates despite a visible mark |
| `05-no-mark.jpg` | Negative example | zero candidates on a mark-negative held-out photo |

These selected pictures are **demo examples**, not an accuracy estimate. They
were selected after inspecting outcomes. Do not add them to training or report
success rates from this selection.

## Measured results to quote

- Container comparison on 18 reserved C04 photos, counting a correct-class box
  with IoU ≥ 0.5: current pilot scanner **12/18** (bottles **11/12**, cans
  **1/6**). A C04 retraining candidate also scored **12/18** and was not
  deployed. This is too small for a general reliability claim.
- BCRS mark v3 on ten reserved photos: **4/5** visible marks found; **0/5**
  false boxes on mark-negative photos at the tested threshold. It missed the
  gold-on-white mark. The reserve was not a fully blind test, and live-camera
  performance is not established.
- Earlier local scanner smoke test across the 88 reviewed whole-container photos:
  **77/88** produced at least one container box; **24/88** decoded a barcode;
  **22/88** did both. These are image-file outcomes, **not** detector recall or
  end-to-end eligibility accuracy; many photos show only one side of a product.

## Tonight's rehearsal

- Keep one physical bottle with a clear barcode, good lighting, and a plain
  background. Test the actual camera before the presentation. Do not promise
  that every live angle will decode.
- Keep the local backup folder available. If live scanning fails, switch to
  `02-heldout-bottle-barcode.jpg` and state that it is a recorded test image.
- Prepare slides for problem, pipeline, team-collected data and group-safe
  split, measured results, failure case, and next work. The live app is the
  demonstration; its checks report automatic observations, not unimplemented
  attribute models.
- Record a short backup screen capture during rehearsal if the check-in permits
  prerecorded fallback. No capture has been made by this run sheet.
