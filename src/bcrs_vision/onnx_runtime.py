"""CPU thread limits and ONNX weight lookup for the hosted (and optional local) ONNX scanner.

ONNX Runtime and PyTorch both default to one thread per physical core of the
host. Inside a CPU-quota container (such as a Hugging Face cpu-basic Space)
that oversubscribes the quota and made ONNX inference several times slower
than PyTorch in our 2-core benchmark, so sessions are rebuilt with the quota.
"""

from __future__ import annotations

import math
from pathlib import Path


def cpu_quota(cgroup_cpu_max: Path = Path("/sys/fs/cgroup/cpu.max")) -> int | None:
    """Whole CPUs allowed by a cgroup v2 quota, or None when the process is not CPU-limited."""
    try:
        quota, period = cgroup_cpu_max.read_text().split()[:2]
        return None if quota == "max" else max(1, math.ceil(int(quota) / int(period)))
    except (OSError, ValueError):
        return None


def onnx_weights(weights: Path) -> Path:
    """The exported ``best.onnx`` beside a ``best.pt`` (see scripts/export_onnx.py)."""
    if weights.suffix == ".onnx":
        return weights
    target = weights.with_suffix(".onnx")
    if not target.is_file():
        raise FileNotFoundError(f"{target} is missing; run python scripts/export_onnx.py first")
    return target


def session_options(threads: int | None):
    """ONNX Runtime options with ``threads`` workers; None keeps its one-per-core default."""
    import onnxruntime
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads or 0
    options.inter_op_num_threads = 1
    return options


def limit_yolo_threads(model, weights: Path, threads: int | None) -> None:
    """Rebuild the ONNX Runtime session behind an Ultralytics ONNX model with ``threads`` workers."""
    from PIL import Image
    import onnxruntime
    if model.predictor is None:  # the backend is created on first use
        model.predict(Image.new("RGB", (64, 64)), device="cpu", verbose=False)
    model.predictor.model.backend.session = onnxruntime.InferenceSession(
        str(weights), session_options(threads), providers=["CPUExecutionProvider"])
