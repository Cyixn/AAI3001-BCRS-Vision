"""Run the detector app without trained weights, for UI and webcam testing.

Uses the real web app, server, barcode reader, frame-quality check and product
catalog. Only the container model is replaced: no bottle or can boxes are
returned, so the "Container" check stays waiting. Use bcrs-detect-app with
--weights for real detection.

    python scripts/run_detector_ui_only.py --port 8768
"""

from __future__ import annotations

import argparse
import io
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any, Sequence

from bcrs_vision.detector_app import _analyse_frame, load_product_catalog, make_handler


class NoModelDetector:
    """Stands in for UltralyticsDetector: same input checks, no container boxes."""

    model_name = "No container model (UI test)"

    def predict(self, image_bytes: bytes, *, fast: bool = False, bulk: bool = False,
                focus: Sequence[float] | None = None, search: int | None = None) -> dict[str, Any]:
        from PIL import Image, UnidentifiedImageError

        try:
            with Image.open(io.BytesIO(image_bytes)) as source:
                source.load()
                image = source.convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ValueError("The uploaded file is not a readable image") from exc
        width, height = image.size
        if width < 16 or height < 16:
            raise ValueError("Image dimensions must be at least 16 by 16 pixels")
        if width * height > 50_000_000:
            raise ValueError("Image dimensions are too large")
        started = time.perf_counter()
        frame_analysis = _analyse_frame(image, fast=fast)
        return {
            "width": width,
            "height": height,
            "detections": [],
            "suppressed_detections": 0,
            "inference_ms": round((time.perf_counter() - started) * 1000, 1),
            **frame_analysis,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8768)
    parser.add_argument("--product-catalog", type=Path, help="Optional photo-checked product-volume JSON catalog")
    args = parser.parse_args()
    handler = make_handler(NoModelDetector(), product_catalog=load_product_catalog(args.product_catalog))
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"Detector app (UI test, no container model): http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
