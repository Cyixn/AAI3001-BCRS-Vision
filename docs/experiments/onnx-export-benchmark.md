# Experiment record: ONNX export and CPU thread limits

## Identity

- Experiment ID: onnx-export-benchmark
- Date: 2026-10-30
- Owner: Lam Jing Hai (C03)
- Objective or hypothesis: Exporting the three runtime PyTorch models to ONNX
  and running them in ONNX Runtime reduces CPU latency, locally and on the
  Hugging Face cpu-basic Space, without changing any prediction.
- Related issue or commit: `6dec872` (export, benchmark, `--onnx`, thread limit),
  `e0d937f` (live in-view window); branch `deploy/cloud`.

## Reproducibility

- Dataset version: 46 unlabelled team phone photos from the Drive collector
  folders C02 and C03 (not in any training, validation or test split).
  Local only, under the Git-ignored `data/raw/drive/`; not committed.
- Manifest path: `configs/runtime-models.json` (models); no image manifest.
- Split seed: not applicable (inference only).
- Code commit: `e0d937f`.
- Model and pretrained checkpoint: the three manifest models: container
  detector `drive-v2-negatives-seed3002` (YOLO26n), mark detector
  `deposit-mark-oct1-v3-960` (YOLO26n), bottle shape classifier
  `warp-mobilenet-v1` (MobileNetV3-Small).
- Configuration file: `scripts/export_onnx.py` (opset 17, dynamic input sizes
  for the YOLO models, ONNX graph simplified with onnxslim; fixed 192x192
  input for the classifier). The cloud comparison used a scratch script that
staged the Space with and without `--onnx`; it is described under Cloud latency.
- Random seed: not applicable.
- Hardware and software environment: laptop, AMD Ryzen AI 7 350 (8 cores,
  16 threads), Windows 11, Python 3.11.9, torch 2.15.0+cpu,
  onnxruntime 1.31.1, ultralytics 8.4.160. Cloud: Hugging Face Space
  `DamonKri/bcrs-vision`, cpu-basic (2 vCPU quota), same package versions.

## Method

```powershell
python scripts/export_onnx.py
python scripts/benchmark_onnx.py data/raw/drive --repeats 3
python scripts/benchmark_onnx.py data/raw/drive --repeats 3 --threads 2
```

Each photo runs once as warm-up and then three timed runs per backend and
input size, at the scanner's detection threshold (0.10). `--threads 2` pins
the process to two cores and gives both backends two threads, to approximate
the Space. Agreement matches each PyTorch box to an ONNX box of the same
class at IoU ≥ 0.5 and reports the largest confidence difference.

## Results

### Prediction agreement

| Model | Boxes matched | PyTorch only | ONNX only | Max confidence difference |
|---|---|---|---|---|
| Container, 640 px | 46 | 0 | 0 | < 0.0001 |
| Container, 1280 px | 80 | 0 | 0 | < 0.0001 |
| Mark, 640 px | 22 | 0 | 0 | < 0.0001 |
| Mark, 1280 px | 16 | 0 | 0 | < 0.0001 |
| Shape classifier | 46/46 same class | | | 0.000004 (probability) |

The ONNX models return the same predictions as the PyTorch checkpoints, so
the accuracy figures recorded for those checkpoints still apply.

### Laptop latency (median per image)

| Model | Size | All cores: PyTorch | All cores: ONNX | Speed-up | 2 cores: PyTorch | 2 cores: ONNX | Speed-up |
|---|---|---|---|---|---|---|---|
| Container | 640 | 120 ms | 93 ms | 1.29x | 252 ms | 241 ms | 1.05x |
| Container | 1280 | 227 ms | 180 ms | 1.26x | 287 ms | 257 ms | 1.11x |
| Mark | 640 | 106 ms | 86 ms | 1.23x | 110 ms | 115 ms | 0.95x |
| Mark | 1280 | 214 ms | 172 ms | 1.24x | 313 ms | 239 ms | 1.31x |
| Shape (batch of 46) | 192 | 100 ms | 33 ms | 3.07x | 158 ms | 54 ms | 2.91x |

Model size: each YOLO checkpoint is 5.4 MB as `.pt` and 10.3 MB as `.onnx`;
the classifier is 6.2 MB and 6.1 MB.

### Thread oversubscription

A first 2-core run left ONNX Runtime at its default of one thread per
physical core. On two pinned cores this made the YOLO models **4-6x slower
than PyTorch** (for example 351 ms against 89 ms at 640 px). A Space
container sees the host's cores but may use only its CPU quota, so the same
oversubscription applies there. The scanner now reads the cgroup quota
(`/sys/fs/cgroup/cpu.max`) and sets both ONNX Runtime and PyTorch to that
many threads; the Space log reports `CPU threads: 2`.

### Cloud latency

Both variants were deployed in turn to the same Space with the thread limit
active (`CPU threads: 2`); only `--onnx` differed. Ten of the 46 photos were
sent from the laptop over one reused HTTPS connection, as a browser does.
"Server" is the scanner's own `inference_ms` (the whole detection pipeline:
face filter, barcode search, rotated views and YOLO calls); "round trip" adds
upload and network time.

| Request | PyTorch: server | PyTorch: round trip | ONNX: server | ONNX: round trip | Server speed-up |
|---|---|---|---|---|---|
| Live frame 640x480 | 1.66 s | 1.96 s (max 4.22) | 0.15 s | 0.42 s (max 0.69) | 11x |
| Live frame 1280x720 | 1.28 s | 2.08 s (max 5.02) | 0.12 s | 0.41 s (max 0.60) | 11x |
| Full photo (bulk search) | 13.27 s | 22.48 s (max 34.3) | 4.60 s | 4.93 s (max 5.45) | 2.9x |

On the Space, ONNX is far faster than PyTorch, unlike on the laptop pinned
to two cores. Live replies now arrive well inside the 3 s track expiry, which
removed the reset-and-reclassify flicker seen in live mode. Together with the
reply-paced in-view window (`e0d937f`), a bottle held still on the Space now
keeps one stable card, in a manual check with the laptop camera.

## Analysis

- Strong cases: on the deployment target, ONNX makes live frames about 11x
  faster and full-photo search about 2.9x faster. The shape classifier gains
  about 3x on every machine. Predictions are unchanged in every case.
- Failure cases: the laptop pinned to two cores did not predict the cloud
  result: there, the YOLO speed-up was only 0.95-1.31x. A laptop core-pinning
  test is therefore not a reliable stand-in for the Space.
- Suspected causes: not isolated. The Space's shared server CPU likely differs
  from the laptop's in vector instructions, cache and contention, and
  PyTorch's CPU path may suffer more from these than ONNX Runtime's kernels.
  The two cloud variants also ran about 15 minutes apart on shared hardware,
  so part of the gap may be load variation; only ten photos were sent.
- Comparison with baseline: before this work the Space ran PyTorch with
  default threads and took 9-23 s per full photo and 2.5-4 s per live frame
  under load. It now takes about 5 s and 0.4 s.
- Decision and next experiment: keep ONNX with the quota-based thread limit
  as the hosted configuration. Locally, `--onnx` is optional and about 1.25x
  faster. Next, repeat the cloud comparison at a quiet time with more photos,
  then try INT8 dynamic quantisation of the YOLO exports and measure latency
  and any change in detections on the same photos.
