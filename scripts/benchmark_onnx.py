"""Compare PyTorch and ONNX Runtime latency and output agreement for the runtime models.

Run scripts/export_onnx.py first. Pass a folder of container photos; the
images are only read locally and nothing is written except the optional
JSON report. Use --threads 2 to approximate the Hugging Face cpu-basic tier.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
from export_onnx import SHAPE_ROLE, YOLO_ROLES, manifest_paths  # noqa: E402
from bcrs_vision.onnx_runtime import limit_yolo_threads, onnx_weights  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def iou(a, b) -> float:
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def agreement(reference, candidate, threshold=0.5) -> tuple[int, int, int, float]:
    """Greedy same-class IoU matching: (matched, reference only, candidate only, max |dconf|)."""
    unmatched = list(candidate)
    matched, conf_gap = 0, 0.0
    for box, cls, conf in sorted(reference, key=lambda r: -r[2]):
        best = max(((iou(box, c[0]), c) for c in unmatched if c[1] == cls), default=(0, None), key=lambda p: p[0])
        if best[1] is not None and best[0] >= threshold:
            unmatched.remove(best[1])
            matched += 1
            conf_gap = max(conf_gap, abs(conf - best[1][2]))
    return matched, len(reference) - matched, len(unmatched), conf_gap


def timed(fn, repeats: int) -> tuple[list[float], object]:
    output = fn()  # warm-up, also the output used for agreement
    times = []
    for _ in range(repeats):
        started = time.perf_counter()
        fn()
        times.append((time.perf_counter() - started) * 1000)
    return times, output


def summarise(times: list[float]) -> dict:
    ordered = sorted(times)
    p90 = statistics.quantiles(ordered, n=10)[-1] if len(ordered) > 1 else ordered[0]
    return {"mean_ms": round(statistics.fmean(ordered), 1), "median_ms": round(statistics.median(ordered), 1),
            "p90_ms": round(p90, 1)}


def bench_yolo(role: str, weights: Path, images, sizes, repeats: int, confidence: float,
               threads: int | None) -> list[dict]:
    from ultralytics import YOLO
    onnx_path = onnx_weights(weights)
    models = {"pytorch": YOLO(str(weights)), "onnx": YOLO(str(onnx_path), task="detect")}
    if threads:
        limit_yolo_threads(models["onnx"], onnx_path, threads)
    rows = []
    for imgsz in sizes:
        times = {name: [] for name in models}
        totals = [0, 0, 0]
        conf_gap = 0.0
        for image in images:
            outputs = {}
            for name, model in models.items():
                run = lambda m=model: m.predict(image, imgsz=imgsz, conf=confidence, device="cpu", verbose=False)[0]
                sample, result = timed(run, repeats)
                times[name].extend(sample)
                outputs[name] = [(b.xyxy[0].tolist(), int(b.cls.item()), float(b.conf.item())) for b in result.boxes]
            matched, ref_only, onnx_only, gap = agreement(outputs["pytorch"], outputs["onnx"])
            totals = [totals[0] + matched, totals[1] + ref_only, totals[2] + onnx_only]
            conf_gap = max(conf_gap, gap)
        pt, ox = summarise(times["pytorch"]), summarise(times["onnx"])
        rows.append({"role": role, "imgsz": imgsz, "pytorch": pt, "onnx": ox,
                     "speedup": round(pt["median_ms"] / ox["median_ms"], 2),
                     "boxes_matched": totals[0], "pytorch_only": totals[1], "onnx_only": totals[2],
                     "max_conf_diff": round(conf_gap, 4)})
        print(json.dumps(rows[-1]), flush=True)
    return rows


def bench_shape(weights: Path, images, repeats: int, threads: int | None) -> dict:
    import numpy as np
    import torch
    from bcrs_vision.condition_preview import ConditionPreview
    preview = ConditionPreview(weights, onnx=True, threads=threads)
    batch = torch.stack([preview.transform(image) for image in images])
    with torch.inference_mode():
        pt_times, pt_logits = timed(lambda: preview.model(batch), repeats)
    ox_times, ox_logits = timed(lambda: preview.session.run(None, {"images": batch.numpy()})[0], repeats)
    pt_probs = pt_logits.softmax(1).numpy()
    ox_probs = torch.from_numpy(ox_logits).softmax(1).numpy()
    pt, ox = summarise(pt_times), summarise(ox_times)
    row = {"role": SHAPE_ROLE, "batch": len(images), "pytorch": pt, "onnx": ox,
           "speedup": round(pt["median_ms"] / ox["median_ms"], 2),
           "argmax_agreement": float((pt_probs.argmax(1) == ox_probs.argmax(1)).mean()),
           "max_prob_diff": round(float(np.abs(pt_probs - ox_probs).max()), 6)}
    print(json.dumps(row), flush=True)
    return row


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, help="Folder of local container photos (searched recursively)")
    parser.add_argument("--sizes", type=int, nargs="+", default=[640, 1280])
    parser.add_argument("--repeats", type=int, default=5, help="Timed runs per image after one warm-up")
    parser.add_argument("--confidence", type=float, default=0.10, help="Matches the scanner's detection threshold")
    parser.add_argument("--threads", type=int, help="Pin to this many CPU cores, e.g. 2 to mimic HF cpu-basic")
    parser.add_argument("--output", type=Path, help="Optional JSON report path")
    args = parser.parse_args(argv)

    if args.threads:
        # Pin the process to N cores: ONNX Runtime ignores OMP_NUM_THREADS, so
        # affinity is the only limit that applies equally to both backends.
        import psutil
        import torch
        psutil.Process().cpu_affinity(list(range(args.threads)))
        torch.set_num_threads(args.threads)
    from PIL import Image
    from PIL import ImageOps
    images = [ImageOps.exif_transpose(Image.open(p)).convert("RGB")
              for p in sorted(args.images.rglob("*")) if p.suffix.lower() in IMAGE_SUFFIXES]
    if not images:
        raise SystemExit(f"No images found in {args.images}")
    print(f"{len(images)} images, sizes {args.sizes}, {args.repeats} repeats, threads={args.threads or 'all'}")

    import onnxruntime
    import torch
    import ultralytics
    paths = manifest_paths()
    report = {"environment": {"platform": platform.platform(), "processor": platform.processor(),
                              "cpu_count": os.cpu_count(), "threads": args.threads,
                              "python": platform.python_version(), "torch": torch.__version__,
                              "onnxruntime": onnxruntime.__version__, "ultralytics": ultralytics.__version__},
              "images": len(images), "repeats": args.repeats, "results": []}
    for role in YOLO_ROLES:
        report["results"].extend(bench_yolo(role, paths[role], images, args.sizes, args.repeats,
                                            args.confidence, args.threads))
    report["results"].append(bench_shape(paths[SHAPE_ROLE], images, args.repeats, args.threads))
    if args.output:
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
