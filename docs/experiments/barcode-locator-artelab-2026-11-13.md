# Barcode locator fine-tuned on ArTe-Lab (2026-11-13)

Question: can a small learned barcode locator replace OpenCV's `cv2.barcode_BarcodeDetector` in `_barcode_regions` (`src/bcrs_vision/detector_app.py`)?

The container detector (`plastic_bottle`, `metal_can`) was **not** changed. ArTe-Lab has barcode close-ups with no container labels; adding a third class to the container dataset would train unlabelled barcodes and containers as background. The locator is a separate 1-class model.

## Data

- **ArTe-Lab "Hough Transform Barcode Collection", dataset no.2 plain** (`1d_barcode_extended_plain.zip`, 215 MB, official page `artelab.dista.uninsubria.it/downloads/datasets/barcode/hough_barcode_1d/`). 365 phone photos (640×480) with binary detection masks. Cite: Zamberletti, Gallo, Albertini, *Robust Angle Invariant 1D Barcode Detection*, ACPR 2013. No licence file ships with the archive; academic use with citation.
- Converted by `scripts/build_barcode_artelab_dataset.py` to YOLO OBB (`cv2.minAreaRect` per mask component, so the output is the same rotated 4-corner polygon the OpenCV locator returns). Split grouped by the 8-character file-name prefix, seed 3001: train 293 / val 35 / test 37 images.
- Output: `data/processed/barcode-artelab-v1/` (gitignored).

## Training

`yolo26n-obb.pt`, imgsz 640, 100 epochs, batch 16, `degrees=30`, `scale=0.5`, seed 3001. Run: `runs/barcode/artelab-obb-n-seed3001/` (gitignored).

ArTe-Lab test split: mAP50 0.994, mAP50-95 0.988. This is in-domain for ArTe-Lab and says little about our scanner.

## In-domain benchmark

`scripts/evaluate_barcode_locator.py` uses the 183 local evidence photos behind `product_catalog.json` (known barcode values). Images are downscaled to a long side of 1280 / 800 / 480 px to stand in for smaller, more distant barcodes. *Located* = a returned polygon contains the barcode centre (centre from a native-resolution ZXing read). *Pipeline* = `_barcode_detail` returns the expected value.

| Long side | Full-frame ZXing | Located: cv2 | Located: OBB | Pipeline decode: cv2 | Pipeline decode: OBB |
|---|---|---|---|---|---|
| native | 183 | 122 | **159** | 183 | 183 |
| 1280 | 146 | 127 | **156** | 157 | 157 |
| 800 | 95 | 123 | **150** | 119 | 120 |
| 480 | 44 | 120 | 120 | 63 | 63 |

Outputs: `runs/barcode/baseline-cv2.json`, `runs/barcode/artelab-obb-n-seed3001-evidence.json`; empty-frame runs `runs/barcode/empty-*.json`; full scanner `runs/barcode/full-scanner-{cv2,obb}.json`.

## Reading

- Located and decode counts are on the image as given, which is what `/api/barcode` sees: the client posts a native-resolution crop of each container.
- The learned locator finds the barcode in 27–37 more of 183 photos at native, 1280 and 800 px. At 480 px both find 120.
- **Same-image decoding does not improve.** When the bars are too small to read, a better box does not help; the crop has the same pixels. The bottleneck at reduced size is decoding, not locating.
- Biases: the evidence photos were chosen because a person could read the barcode; one seed.

## Where the locator runs in the app

Traced from `detector_web/detector.js` and `detector_app.py`:

| Path | Locator called? | Effect of swapping cv2 → OBB |
|---|---|---|
| `/api/barcode` (live and still): the client posts each tracked container's **native-camera crop**, no `region` hint | Yes, when full-frame ZXing fails on the crop | This is the *Pipeline decode* column above: no gain |
| "Barcode located" hint (`container-tracks.js` `barcodeLocated`, `live-boxes.js`) | Yes, from the same `/api/barcode` response | +29 / +27 more located at 1280 / 800 px |
| `/api/detect?mode=live&batch=1` | **No**: `fast and bulk` sets `boxes_only`, which skips localisation | None |
| `/api/detect?batch=1` (still) | Yes, but regions only feed rotated recovery views when ≤ 1 upright box | None measured (below) |

No UI code sends a `region` to `/api/barcode`; the `region` branch in `_barcode_detail` is unused by the current client.

### Full scanner, locator swapped

`scripts/evaluate_full_scanner.py`, run through a wrapper that replaces `detector_app._barcode_regions`. Models as on `main` (what the Space runs): `mix25negreal-s-seed3003/weights/best.pt` for both `container` and `container_bulk`, box check `box-type-v3-detboxes/seed3002`. Weights restored from `origin/main` and checked against the manifest SHA-256. The cv2 rows reproduce `deployed-rescore-2026-11-13.md` exactly.

| Path | Locator | real_single F1 | real_multi F1 | Empty frames boxed (of 207) | Live sweep: empty frames boxed by any / ≥ 2 calls |
|---|---|---|---|---|---|
| Still | cv2 | 0.892 | 0.719 | 5 | — |
| Still | OBB | 0.892 | 0.719 | 5 | — |
| Live, per frame | cv2 | 0.894 | 0.781 | 3 | 100 / 27 |
| Live, per frame | OBB | 0.894 | 0.781 | 3 | 100 / 27 |

Every count (correct, extra, missed, wrong class) is identical between locators.

Note: the `testing` branch's `configs/runtime-models.json` still names `drive-v2-negatives-seed3002` (YOLO26n) as `container`; `main` uses `mix25negreal-s-seed3003` for both.

### False alarms and cost

207 barcode-free frames (`data/interim/no-container-frames/holdout`) at 1280 px, CPU:

| Locator | Frames with a region | Median / p90 time per frame |
|---|---|---|
| cv2 | 0 | 8.2 / 9.2 ms |
| OBB (PyTorch, CPU) | 0 | 23.1 / 25.7 ms |

ONNX export of the locator was not tried.

## Conclusion

The ArTe-Lab locator does not read more barcodes or change container detection on any path the UI calls. Its only visible effect would be the "barcode located" hint showing up on more items, at about +15 ms CPU per `/api/barcode` call. Not worth shipping for decoding. Reading small barcodes is limited by pixels on the bars (camera resolution and distance), not by locating them.

## Not changed

No app code, model manifest or deployment was changed.
