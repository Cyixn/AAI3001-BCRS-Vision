# System architecture

This describes the scanner as built. The original proposal (one multi-label
attribute classifier feeding a likely-eligible / likely-ineligible / manual-check
rule engine) is in [Project scope](project-scope.md); the final system uses
separate specialised models and a barcode-first verdict instead.

## Overview

One Python server (`src/bcrs_vision/detector_app.py`) serves a browser page
(`src/bcrs_vision/detector_web/`) and its inference endpoints. The same server
runs locally on a laptop GPU or CPU, and on a CPU Hugging Face Space with ONNX
Runtime.

```text
Browser (webcam, phone camera or uploaded photos)
  |  frames, capped at 1920 px
  v
/api/detect      container detector + face filter + box check  -> item boxes
  |
Browser tracker  per-item ID, colour, type votes, evidence      (container-tracks.js)
  |  native-resolution crop of one item at a time
  v
/api/barcode     ZXing / OpenCV reader, with locate and upscale retries
/api/mark-preview BCRS mark detector, with rotated and split retries
/api/condition   bottle or can shape head (intact / crushed)
  |
Browser          checklist, verdict, guidance, batch, JSON export  (verdict.js, detector.js)
```

`/api/health` reports which models are loaded and which container types have a
shape model.

## Stages

**Container detection.** A YOLO model (`mix25negreal-s`) finds `plastic_bottle`
and `metal_can`. Live frames use one 960 px full-frame pass plus one rotating
640 px search view. Stills and photos sweep quarter turns and overlapping crops
so small and sideways items are found. Merge rules drop fragments and enclosing
boxes. The YuNet face detector removes face-centred proposals, and on the live
path a small classifier (box check: bottle / can / other) drops boxes that are
not containers. Details: [scanner guide](detector-app.md).

**Tracking.** The browser associates boxes across frames by geometry. Each
item keeps a type vote history, barcode reads, mark observations and shape
results. Tracks need two detections to appear and are removed three seconds
after leaving view. This is not re-identification: touching or crossing items
can swap IDs.

**Close-up checks.** A single worker takes the least recently inspected item and
sends its full-resolution crop to the three detail endpoints. Codes and marks
outside the item's box are ignored, so a neighbour cannot lend its evidence.

- *Barcode.* ZXing/OpenCV decoding with localised rotation retries, and 2x/3x
  upscaling for small crops. Live tracks need two matching reads; a still needs
  one. A decoded code is looked up in the bundled product list
  (`product_catalog.json`, 111 products) for type and volume, but it never
  shortcuts the decoding.
- *BCRS mark.* YOLO detector (`deposit-mark-v4-1280`) at 1280 px, with
  quarter-turn and split-crop retries when nothing scores 0.75.
- *Shape.* MobileNetV3-Small with a shared frozen backbone and one head per
  type: bottles trained on WaRP-C, cans on Portland State plus team cans.
  Below 0.80 the result is "unclear".

**Verdict.** `verdict.js` turns the evidence into one of three verdicts:

```text
no confirmed barcode                         -> try again
barcode listed, camera clearly sees other type -> rejected
barcode listed, camera still unsure of type  -> try again
no BCRS mark (score >= 0.75) next to barcode -> try again
listed volume outside 150 ml - 3 L           -> try again
otherwise                                    -> accepted
```

"Next to" means within one barcode short side, in frame pixels, seen within
1.5 s of the barcode. Damage and crushed shape are shown but do not change the
verdict: under the team's rule a damaged container is ineligible only when the
damage stops the barcode or mark from being read.

**Output.** Each item card shows its checklist (container, barcode, volume, mark,
shape), damage or crushed-shape meter, verdict and one capture hint. Items can
be saved to a batch. **Export scan** writes a version-2 JSON report.

## Deployment

| | Local | Hugging Face Space |
| --- | --- | --- |
| Command | `python -m bcrs_vision.detector_app --device 0` | `... --device cpu --onnx --host 0.0.0.0 --port 7860` |
| Inference | PyTorch on GPU, MPS or CPU | ONNX Runtime on 2 vCPU (box check stays PyTorch) |
| Models | `configs/runtime-models.json` | same, checked by SHA-256 before upload |

See [Cloud deployment](cloud-deployment.md).

## Code map

| Path | Role |
| --- | --- |
| `src/bcrs_vision/detector_app.py` | HTTP server, container detection and merge rules, barcode reading |
| `src/bcrs_vision/box_type.py` | Box check classifier |
| `src/bcrs_vision/mark_preview.py` | BCRS mark detector wrapper |
| `src/bcrs_vision/condition_preview.py` | Shape models (separate or merged) |
| `src/bcrs_vision/product_catalog.py` | Product list loader |
| `src/bcrs_vision/onnx_runtime.py` | ONNX paths and CPU thread limits |
| `src/bcrs_vision/detector_web/` | Scanner page: tracking, verdict, guidance, export |
| `src/bcrs_vision/data/`, `annotation_workbench.py`, `mark_workbench.py`, `multi_box_workbench.py` | Dataset tools and labelling workbenches |
| `scripts/` | Dataset builders, training, evaluation, ONNX export, deployment |

## Licensing

Ultralytics is AGPL-3.0. WaRP-C is CC0. The Portland State dataset has no
licence found, so the can shape model must not be redistributed until that is
cleared.
