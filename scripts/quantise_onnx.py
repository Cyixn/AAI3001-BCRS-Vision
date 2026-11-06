"""INT8 static quantisation of a runtime YOLO ONNX export (experiment; not used by the scanner).

Calibration inputs are the exact tensors the scanner feeds ONNX Runtime on the given
photos: the full bulk container search, or the mark preview with its rotate and split
fallbacks. Writes ``best.int8.onnx`` beside ``best.onnx``. Results:
docs/experiments/onnx-int8-and-call-count-2026-11-03.md.

    python scripts/quantise_onnx.py container data/processed/container-drive-v2-base/images/train
"""

from __future__ import annotations

import argparse
import random
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
ROLES = {"container": "container", "mark": "bcrs_mark"}
# Stay quantised: convs, attention and the SiLU/add/concat between them. Leaving the
# activations in float costs a dequantise/quantise pair around every conv.
QUANTISED_OPS = ["Conv", "MatMul", "Mul", "Add", "Sigmoid", "Concat", "MaxPool", "Resize", "Split", "Softmax"]


def float_nodes(names: list[str]) -> list[str]:
    """Detect-head nodes kept in float: the decode, and each branch's last conv.

    The decode mixes pixel coordinates and 0-1 scores in one tensor, and the last convs
    emit raw box distances and class logits; one shared INT8 scale there skews confidence.
    """
    return [name for name in names if name.startswith("/model.23/") and (
        "/cv" not in name or re.search(r"/cv[23]\.\d/cv[23]\.\d\.2/", name))]


def record_inputs(role: str, onnx_path: Path, photos: list[Path], folder: Path, every: int) -> None:
    """Save every ``every``-th model input the scanner produces on ``photos``."""
    import numpy as np
    from compare_detection_resolution import image_payload
    if role == "container":
        from bcrs_vision.detector_app import UltralyticsDetector
        runner = UltralyticsDetector(onnx_path, device="cpu", display_confidence=.30)
        run, model = (lambda payload: runner.predict(payload, bulk=True)), runner._model
    else:
        from bcrs_vision.mark_preview import MarkPreview
        runner = MarkPreview(onnx_path, input_size=1280, rotated_fallback=True, split_fallback=True)
        run, model = runner.predict, runner.model
    run(image_payload(photos[0], "still")[0])  # creates the ONNX Runtime backend
    backend = model.predictor.model.backend
    session, seen = backend.session, [0]

    class Recorder:
        def __getattr__(self, name):
            return getattr(session, name)

        def run(self, names, feed):
            if seen[0] % every == 0:
                np.save(folder / f"{seen[0]:05d}.npy", next(iter(feed.values())))
            seen[0] += 1
            return session.run(names, feed)

    backend.session = Recorder()
    for photo in photos:
        run(image_payload(photo, "still")[0])
    backend.session = session


def quantise(role: str, photos: list[Path], every: int = 3) -> Path:
    import numpy as np
    import onnx
    from export_onnx import manifest_paths
    from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat,
                                          QuantType, quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process
    from bcrs_vision.onnx_runtime import onnx_weights

    source = onnx_weights(manifest_paths()[ROLES[role]])
    target = source.with_suffix(".int8.onnx")
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        record_inputs(role, source, photos, folder, every)
        prepared = folder / "prepared.onnx"
        # Symbolic shape inference fails on the dynamic-size export; ONNX's own still runs.
        quant_pre_process(str(source), str(prepared), skip_symbolic_shape=True)

        class Reader(CalibrationDataReader):
            def __init__(self):
                self.files = iter(sorted(folder.glob("*.npy")))

            def get_next(self):
                path = next(self.files, None)
                return None if path is None else {"images": np.load(path)}

        names = [node.name for node in onnx.load(str(prepared)).graph.node]
        quantize_static(str(prepared), str(target), Reader(), quant_format=QuantFormat.QDQ,
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                        per_channel=True, op_types_to_quantize=QUANTISED_OPS,
                        nodes_to_exclude=float_nodes(names), calibrate_method=CalibrationMethod.MinMax)
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("role", choices=ROLES)
    parser.add_argument("photos", type=Path, nargs="+", help="Calibration photo folders; keep check photos out")
    parser.add_argument("--limit", type=int, default=40, help="Photos sampled (seed 0) for calibration")
    parser.add_argument("--every", type=int, default=3, help="Keep every Nth model input")
    args = parser.parse_args(argv)
    photos = sorted(p for folder in args.photos for p in folder.iterdir()
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not photos:
        parser.error("no photos found")
    random.Random(0).shuffle(photos)
    print(f"Wrote {quantise(args.role, photos[:args.limit], args.every)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
