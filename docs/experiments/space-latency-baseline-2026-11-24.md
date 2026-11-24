# Experiment record: hosted scanner latency baseline

## Identity

- Experiment ID: space-latency-baseline-2026-11-24
- Date: 2026-11-24
- Owner: Lam Jing Hai (C03)
- Objective or hypothesis: Measure where time goes on the cpu-basic Space with
  the current models before choosing speed work. The 2026-11-22 handoff
  expected the larger container model (`mix25negreal-s`, YOLO s) to dominate,
  especially on batch photos.
- Related issue or commit: branch `perf/space-speed`; Space deployed from
  `5ae9fe2` with the merged bottle+can shape model (`shape-shared-v2`).

## Reproducibility

- Dataset version: 139 team phone photos (12.5 MP Pixel captures) from the
  Drive, copied to the Git-ignored `data/raw/speed-test/` in three folders:
  `Bottles` (43), `Cans` (12) and `Multi-Item` (84, of which 24 test and 60
  train scenes). Inference only; nothing was trained on them here.
- Manifest path: `configs/runtime-models.json` at `5ae9fe2`.
- Split seed: not applicable. The script takes 12 photos spread evenly across
  each folder's sorted file list.
- Code commit: this branch; measurement script `scripts/benchmark_space.py`.
- Model and pretrained checkpoint: container and bulk `mix25negreal-s-seed3003`
  (ONNX), box check `box-type-v3-detboxes` (PyTorch), mark
  `deposit-mark-v4-1280-seed3001` (ONNX), shape `shape-shared-v2` (ONNX).
- Configuration file: the Space Dockerfile (`--device cpu --onnx`, threads
  from the 2-vCPU quota).
- Random seed: not applicable.
- Hardware and software environment: Hugging Face Space
  `DamonKri/bcrs-vision`, cpu-basic (2 vCPU, 16 GB). Client: desktop in
  Singapore, Intel Core i5-12400F, Python 3.13.14, onnxruntime 1.31.1,
  ultralytics 8.4.160.

## Method

```powershell
python scripts/benchmark_space.py data/raw/speed-test --per-group 12 --live-clip data/webcam-train/metal_can__fnn__1.mp4
```

The script reproduces the browser's requests: photos are resized to a 2560 px
long edge at JPEG quality 0.90 and sent to `/api/detect?batch=1`; live frames
are 1280x720 at quality 0.85, and each frame sends detection, barcode, mark and
shape requests together, as the page does when every check is due. All times
are client wall-clock times, so they include the network round trip. One warm-up
request precedes the photo set.

## Results

Network and start-up:

| Measure | Result |
| --- | --- |
| Round trip (`/api/health`), median | 0.33 s |
| First request after 48 h of sleep (earlier run, same day) | 32.7 s |

Photos (`/api/detect?batch=1`):

| Folder | n | Median | p90 | Max | Containers found (median / max) |
| --- | --- | --- | --- | --- | --- |
| Bottles | 12 | 0.96 s | 1.10 s | 1.18 s | 1 / 1 |
| Cans | 12 | 0.91 s | 1.03 s | 1.06 s | 1 / 2 |
| Multi-Item | 12 | 1.01 s | 1.15 s | 1.52 s | 5 / 9 |
| All | 36 | 0.95 s | 1.10 s | 1.52 s | |

Live frame with all four checks sent together (12 frames of a held F&N can):

| Request | Median | p90 | Max |
| --- | --- | --- | --- |
| `/api/detect` (live) | 0.86 s | 0.95 s | 2.13 s |
| `/api/barcode` | 0.79 s | 0.85 s | 1.84 s |
| `/api/mark-preview` | **1.59 s** | 1.66 s | 3.69 s |
| `/api/condition` | 0.43 s | 0.79 s | 3.78 s |
| Whole frame (all four returned) | **1.62 s** | 1.84 s | 3.78 s |

An earlier run the same day sent live detection alone on 15 webcam frames:
median 0.59 s.

## Analysis

- Photos are not the problem. With the network round trip removed, a photo
  takes about 0.6 s on the server, and nine containers in one photo add only
  about 0.1 s. The larger container model does not make batch photos slow.
- The live view is limited by the mark check. When every check is due, the
  frame waits for `/api/mark-preview` (median 1.59 s), about twice any other
  request. The mark model changed to `deposit-mark-v4-1280` (1280 px input)
  on 2026-11-14; the input size is the suspected cause, but this run did not
  isolate it.
- The checks compete for the two vCPUs. Live detection alone took 0.59 s; with
  the other three requests running it took 0.86 s.
- About 0.33 s of every request is the network round trip from Singapore, which
  no model change can remove. Sleep after 48 h idle costs about 33 s once.
- Limitations: one client location and time of day; the live test used one
  clip of one can; the page throttles the mark request (it is not sent on every
  frame), so the whole-frame figure is the worst case rather than the average.

Decision and next experiment: reorder the 2026-11-22 handoff. First measure the
mark model alone at smaller input sizes on the Space, checking that small
Deposit Marks are still found; then apply the thread settings (no busy-waiting,
single OpenCV thread, `OMP_NUM_THREADS=2`) and repeat this run to see whether
contention falls. Container-model changes (YOLO n for live, INT8) are lower
priority because photos are already about 1 s.
