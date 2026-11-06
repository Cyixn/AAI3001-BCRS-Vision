# Experiment record: smaller phone uploads

## Identity

- Experiment ID: phone-upload-size
- Date: 2026-11-02
- Objective or hypothesis: The phone sends larger images than the detector
  uses. Live frames went up at a 1920 px edge, JPEG quality 0.94; stills went
  up at full camera resolution (captures at 0.98, picked photos as the original
  file). Smaller uploads cut mobile upload time without changing detections.

## Method

- Images: the 35 labelled test images of `container-drive-v2-base`
  (35 ground-truth boxes; long edge 1280 to 4080 px).
- Each image is resized and JPEG-encoded as the browser does, then sent through
  `UltralyticsDetector.predict` with the hosted settings: container
  `best.onnx`, ONNX Runtime with 2 threads, confidence 0.10, display 0.30.
- Still: one full bulk request (`/api/detect?batch=1`).
- Live: one fast request per search view (all views), with the results
  merged at IoU 0.5, approximating what live tracking collects over a sweep.
- Scoring: a ground-truth box is found when a displayed box overlaps it at
  IoU ≥ 0.5; recall is reported with and without a correct class. False boxes
  are displayed boxes that match no ground truth. Barcode values are distinct
  values decoded from the detect response.
- The scoring script was a scratch file; `scripts/compare_detection_resolution.py`
  now uses the same upload sizes.

## Results

| Request | Upload | Mean size | Recall (class) | False boxes | Barcode values | Server time per request |
|---|---|---|---|---|---|---|
| Still | full size, q0.98 (before) | 1135 KB | 35/35 | 4 | 12 | 1956 ms |
| Still | 2560 px, q0.90 (**new**) | 315 KB | 35/35 | 3 | 12 | 1546 ms |
| Still | 2048 px, q0.90 | 235 KB | 35/35 | 6 | 12 | 1387 ms |
| Still | 1600 px, q0.85 | 144 KB | 35/35 | 5 | 11 | 1267 ms |
| Live | 1920 px, q0.94 (before) | 290 KB | 35/35 | 7 | 0 | 149 ms |
| Live | 1280 px, q0.80 | 100 KB | 35/35 | 8 | 0 | 114 ms |
| Live | 1280 px, q0.85 (**new**) | 117 KB | 35/35 | 7 | 0 | 111 ms |
| Live | 960 px, q0.80 | 59 KB | 35/35 | 6 | 0 | 102 ms |

Server times are from a laptop limited to 2 threads, not from the Space.
Live requests do not decode barcodes on the full frame; barcodes are read from
full-resolution item crops sent to `/api/barcode`, which this change does not
touch.

## Decision

- Live frames: 1280 px at quality 0.85. Same recall and false-box count as
  before at 2.5x less data and about 25% less server time.
- Stills (captures and picked photos): the detect request uses a 2560 px copy
  at quality 0.90. Same recall and barcode reads, one fewer false box, 3.6x less
  data and about 20% less server time. Item crops for barcode, mark and shape
  still come from the full-resolution image. 2048 px added false boxes, so it
  was not chosen.
- 960 px live frames also scored well, but the test photos are mostly close-up.
  Distant or small containers in a wide live view were not tested, so the
  larger 1280 px setting was kept.

## Limits

- 35 images and 35 boxes; small differences in false boxes are within noise.
- Network time on a phone was not measured; the gain is fewer bytes per request.
- Test photos are 4:3 stills, not 16:9 camera frames.
