# Experiment record: fewer model calls and INT8 quantisation

## Identity

- Experiment ID: onnx-int8-and-call-count
- Date: 2026-11-03
- Objective or hypothesis: A full photo spends most of its time in 39 sequential
  YOLO calls (full frame plus 38 discovery views). Either fewer or cheaper calls
  (batching, calling ONNX Runtime directly, skipping covered views) or INT8 static
  quantisation cuts that time without losing items or Deposit Marks.
- Follows: [onnx-export-benchmark.md](onnx-export-benchmark.md), which listed INT8 as
  the next experiment.

## Setup

- Models: the manifest container (`drive-v2-negatives-seed3002`) and mark
  (`deposit-mark-oct1-v3-960`) ONNX exports.
- Hardware: laptop (AMD Ryzen AI 7 350), process pinned to 2 cores with 2 ONNX Runtime
  threads, to approximate the Space. onnxruntime 1.31.1, ultralytics 8.4.160.
- Photos: the 35 labelled test photos of `container-drive-v2-base` (one item each),
  stills sent at 2560 px, JPEG quality 0.90, with the hosted settings (bulk 960 px,
  confidence 0.10, display 0.30). Agreement also uses its 16 validation photos and the
  77 odd-numbered close-ups in `data/interim/logo-crops` (Deposit Mark close-ups).
- Quantisation: `scripts/quantise_onnx.py`. ONNX Runtime static QDQ, unsigned 8-bit
  activations, signed 8-bit per-channel weights, MinMax calibration. Calibration inputs
  are the exact tensors the scanner feeds the model: container from 40 train photos
  (527 inputs), mark from the 30 even-numbered logo close-ups plus 15 train photos (83
  inputs). None of the check photos was used for calibration.

## Results

### Where a full photo's time goes (baseline)

Median 2.50 s per photo; 39 YOLO calls on every test photo. Per photo, about 1.30 s is
ONNX inference, 0.41 s is Ultralytics pre- and post-processing and call overhead,
and 0.60 s is the rest of the pipeline (face filter, barcodes, merging).

### Fewer or cheaper calls

| Option | Finding | Outcome |
|---|---|---|
| Batch the views | ONNX Runtime with 2 threads: 49.8, 52.7 and 51.5 ms per 640x640 image at batch 1, 4 and 8 (36.2, 42.3 and 37.6 ms at 640x448). | No gain; not pursued. |
| Call ONNX Runtime directly | The export is not NMS-free: it outputs 8400 raw anchors (`[batch, 6, anchors]`), so non-maximum suppression would have to be rewritten. The most it could save is the 0.41 s overhead, and preprocessing would still be needed. | Not pursued. |
| Skip views a confident full-frame box covers | A box of confidence ≥ 0.6 covers ≥ 50% of 32% of views, ≥ 70% of 15%, and ≥ 90% of 2%. | Not shipped; see below. |

The views exist to find a second, smaller item on a table. Skipping a view that is half
covered by one item can miss another item in its other half. Every labelled photo in
`data/processed` holds a single item, so the effect on multi-item photos could not be
measured. Only covers of 90% or more are safe, and they save about 2% of views.

### INT8 latency

Model time on identical recorded pipeline inputs, float and INT8 interleaved, 12 test
photos with 3 rounds each:

| Variant | Model time per full photo | Speed-up |
|---|---|---|
| Float ONNX | 1462 ms | 1.00x |
| INT8, Conv and MatMul only | 1046 ms | 1.40x |
| INT8, convs and activations (chosen) | 858 ms | 1.70x |
| Same, rebuilt by `scripts/quantise_onnx.py` | 871 ms | 1.68x |

Quantising only Conv and MatMul leaves every SiLU in float, so each conv carries a
dequantise and quantise pair. The chosen variant quantises activations too and keeps
only the Detect head's decode and the final conv of each branch in float. The file is
2.9 MB instead of 9.5 MB.

Single calls (median, including Ultralytics overhead): container 88 → 64 ms at
640 px and 154 → 97 ms at 960 px; mark 78 → 64 ms at 640 px and 184 → 138 ms at 1280 px.
A full mark preview (1280 px with rotate and split fallbacks) went from 817 to 591 ms.

End-to-end full-photo timings were too noisy on the laptop to rank the variants:
float alone gave a 2.50 s median and a 2.91 s mean across two runs.

### INT8 agreement with float (same class, IoU ≥ 0.5, confidence ≥ 0.10)

| Model | Photos | Matched | Float only | INT8 only | Max confidence difference |
|---|---|---|---|---|---|
| Container, 640 | 51 | 51 | 0 | 4 | 0.44 |
| Container, 960 | 51 | 62 | 1 | 7 | 0.71 |
| Mark, 640 | 112 | 103 | 12 | 2 | 0.26 |
| Mark, 1280 | 112 | 97 | 8 | 6 | 0.40 |
| Mark preview as served (conf 0.25) | 112 | 78 | 5 | 7 | 0.25 |
| Full container search, displayed boxes | 35 | 37 | 3 | 2 | 0.27 |

Unlike the float ONNX export, which matched PyTorch exactly, INT8 changes predictions.

- Container, scored against labels: float and INT8 both find all 35 test items with
  the correct class; false boxes 5 (float) and 4 (INT8). A repeat run at 960 px found
  only two INT8-only boxes, both low-confidence (0.16 and 0.28) and covering more than
  half the photo, which the display floor of 0.30 hides.
- Mark preview: 4 of the 5 marks lost under INT8 are tiny, 0.06–0.15% of the photo.
  `C02-P50-06.jpg` loses its only mark, a 0.50-confidence box covering 0.09% of the
  photo. In `LOGO-1027-172.jpg`, two small marks (0.43, 0.37) are replaced by one
  larger box. Photos with any mark: 64 (float) and 65 (INT8).

## Decision

- Not deployed. The scanner still loads `best.onnx`; `best.int8.onnx` is only written
  by the script.
- Mark model: keep it in float. INT8 drops small, distant Deposit Marks, which are the
  hardest cases the split fallback exists for.
- Container model: INT8 is a candidate. It is 1.7x faster in model time and no worse
  on the 35 labelled photos, but its outputs differ and the set is small. It would save
  about 0.6 s of the 2.5 s per photo on the laptop.
- The gain on the Space is unmeasured. Fast INT8 convolutions depend on the CPU's
  vector instructions (VNNI). The laptop has them; the Space's shared CPU may not. Before
  adopting INT8, deploy the container INT8 model to the Space and repeat the cloud
  comparison in onnx-export-benchmark.md.

## Limits

- The test and validation photos each hold one item, so multi-item scenes, where
  quantisation could drop a weak second box, are untested.
- The logo close-ups are unlabelled, so mark agreement measures change from float,
  not accuracy.
- Repeated runs differed slightly at boxes near the 0.10 threshold.
