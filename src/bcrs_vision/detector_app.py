"""Local upload and continuous-camera application for a trained detector."""

from __future__ import annotations

import argparse
import io
import json
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from typing import Any, Protocol, Sequence
from urllib.parse import unquote


ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}
DEFAULT_MAX_UPLOAD_BYTES = 20 * 1024 * 1024


class Detector(Protocol):
    model_name: str

    def predict(self, image_bytes: bytes) -> dict[str, Any]: ...


class UltralyticsDetector:
    """One loaded Ultralytics model shared by local HTTP requests."""

    def __init__(self, weights: Path, *, device: str = "0", confidence: float = 0.25):
        if not weights.is_file():
            raise FileNotFoundError(f"Detector weights not found: {weights}")
        if not 0 < confidence <= 1:
            raise ValueError("confidence must be greater than 0 and at most 1")
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                'Detector dependencies are missing. Install with: pip install -e ".[train]"'
            ) from exc
        self._model = YOLO(str(weights.resolve()))
        self._device = device
        self._confidence = confidence
        self._lock = threading.Lock()
        self.model_name = weights.name

    def predict(self, image_bytes: bytes) -> dict[str, Any]:
        try:
            from PIL import Image, UnidentifiedImageError
        except ImportError as exc:  # pragma: no cover - supplied by training extra
            raise RuntimeError("Pillow is required for image inference") from exc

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

        frame_analysis = _analyse_frame(image)

        started = time.perf_counter()
        with self._lock:
            result = self._model.predict(
                source=image,
                conf=self._confidence,
                device=self._device,
                verbose=False,
            )[0]
        elapsed_ms = (time.perf_counter() - started) * 1000
        names = result.names
        detections: list[dict[str, Any]] = []
        for box in result.boxes:
            class_id = int(box.cls.item())
            coordinates = [round(float(value), 2) for value in box.xyxy[0].tolist()]
            x1, y1, x2, y2 = coordinates
            crop = image.crop(
                (
                    max(0, int(x1)),
                    max(0, int(y1)),
                    min(width, int(x2)),
                    min(height, int(y2)),
                )
            )
            detections.append(
                {
                    "class_id": class_id,
                    "class_name": str(names[class_id]),
                    "confidence": round(float(box.conf.item()), 6),
                    "bbox_xyxy": coordinates,
                    "appearance_hash": _average_hash(crop),
                }
            )
        detections.sort(key=lambda item: item["confidence"], reverse=True)
        return {
            "width": width,
            "height": height,
            "detections": detections,
            "inference_ms": round(elapsed_ms, 1),
            **frame_analysis,
        }


def _average_hash(image: Any) -> str:
    """Return a compact appearance signature for estimating distinct viewpoints."""
    if image.width == 0 or image.height == 0:
        return "0" * 16
    grayscale = image.convert("L").resize((8, 8))
    pixel_source = getattr(grayscale, "get_flattened_data", grayscale.getdata)
    pixels = list(pixel_source())
    average = sum(pixels) / len(pixels)
    bits = "".join("1" if value >= average else "0" for value in pixels)
    return f"{int(bits, 2):016x}"


def _analyse_frame(image: Any) -> dict[str, Any]:
    """Measure capture quality and attempt conventional 1-D barcode decoding."""
    try:
        import cv2
        import numpy as np
    except ImportError as exc:  # pragma: no cover - supplied by training extra
        raise RuntimeError("OpenCV and NumPy are required for frame analysis") from exc

    rgb = np.asarray(image)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())
    reasons: list[str] = []
    if blur_score < 20:
        reasons.append("blurred")
    if brightness < 25:
        reasons.append("too_dark")
    elif brightness > 235:
        reasons.append("too_bright")

    barcodes: list[dict[str, Any]] = []
    try:
        detector = cv2.barcode_BarcodeDetector()
        # Try native pixels first; small/soft barcodes sometimes decode only
        # after upscaling. Coordinates from the fallback are mapped back to the
        # original frame so browser overlays remain aligned.
        def candidates():
            yield cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), 1, None
            if max(image.width, image.height) <= 2560:
                yield cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), 2, None
            if max(image.width, image.height) <= 1800:
                yield cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC), 3, None
            yield cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE), 1, "cw"
            yield cv2.rotate(gray, cv2.ROTATE_90_COUNTERCLOCKWISE), 1, "ccw"

        for pixels, scale, rotation in candidates():
            found, decoded, barcode_types, points = detector.detectAndDecodeWithType(pixels)
            if not found or points is None:
                continue
            for index, value in enumerate(decoded):
                if not value:
                    continue
                polygon = points[index]
                coordinates = [(float(point[0]) / scale, float(point[1]) / scale) for point in polygon]
                if rotation == "cw":
                    coordinates = [(y, image.height - x) for x, y in coordinates]
                elif rotation == "ccw":
                    coordinates = [(image.width - y, x) for x, y in coordinates]
                xs = [x for x, _ in coordinates]
                ys = [y for _, y in coordinates]
                barcodes.append(
                    {
                        "value": str(value),
                        "type": str(barcode_types[index]),
                        "bbox_xyxy": [min(xs), min(ys), max(xs), max(ys)],
                    }
                )
            if barcodes:
                break
    except cv2.error:
        pass

    return {
        "frame_quality": {
            "usable": not reasons,
            "blur_score": round(blur_score, 1),
            "brightness": round(brightness, 1),
            "reasons": reasons,
        },
        "barcodes": barcodes,
    }


def make_handler(
    detector: Detector, *, max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES
) -> type[BaseHTTPRequestHandler]:
    web = files("bcrs_vision").joinpath("detector_web")
    assets = {
        "/": ("index.html", "text/html; charset=utf-8"),
        "/detector.css": ("detector.css", "text/css; charset=utf-8"),
        "/detector.js": ("detector.js", "text/javascript; charset=utf-8"),
        "/inspection-report.js": ("inspection-report.js", "text/javascript; charset=utf-8"),
    }

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            route = unquote(self.path.split("?", 1)[0])
            if route == "/api/health":
                self._send_json(
                    HTTPStatus.OK,
                    {"status": "ready", "model": detector.model_name},
                )
                return
            if route in assets:
                name, mime = assets[route]
                self._send(HTTPStatus.OK, web.joinpath(name).read_bytes(), mime)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            route = unquote(self.path.split("?", 1)[0])
            if route != "/api/detect":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            try:
                content_type = self.headers.get("Content-Type", "").split(";", 1)[0].lower()
                if content_type not in ALLOWED_IMAGE_TYPES:
                    raise ValueError("Upload a JPEG, PNG, or WebP image")
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0:
                    raise ValueError("The image upload is empty")
                if length > max_upload_bytes:
                    raise ValueError("The image exceeds the 20 MB upload limit")
                result = detector.predict(self.rfile.read(length))
                self._send_json(HTTPStatus.OK, result)
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception:
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": "Detector inference failed. Check the local server output."},
                )

        def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
            self._send(
                status,
                json.dumps(payload).encode("utf-8"),
                "application/json; charset=utf-8",
            )

        def _send(self, status: HTTPStatus, data: bytes, mime: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' blob:; media-src blob:; style-src 'self'; script-src 'self'; connect-src 'self'")
            self.end_headers()
            self.wfile.write(data)

    return Handler


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--device", default="0", help="GPU index such as 0, or cpu")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--port", type=int, default=8768)
    args = parser.parse_args(argv)
    detector = UltralyticsDetector(
        args.weights,
        device=args.device,
        confidence=args.confidence,
    )
    handler = make_handler(detector)
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"Detector app: http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
