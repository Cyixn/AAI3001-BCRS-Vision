"""Local upload and camera-snapshot application for a trained detector."""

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
            detections.append(
                {
                    "class_id": class_id,
                    "class_name": str(names[class_id]),
                    "confidence": round(float(box.conf.item()), 6),
                    "bbox_xyxy": [round(float(value), 2) for value in box.xyxy[0].tolist()],
                }
            )
        detections.sort(key=lambda item: item["confidence"], reverse=True)
        return {
            "width": width,
            "height": height,
            "detections": detections,
            "inference_ms": round(elapsed_ms, 1),
        }


def make_handler(
    detector: Detector, *, max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES
) -> type[BaseHTTPRequestHandler]:
    web = files("bcrs_vision").joinpath("detector_web")
    assets = {
        "/": ("index.html", "text/html; charset=utf-8"),
        "/detector.css": ("detector.css", "text/css; charset=utf-8"),
        "/detector.js": ("detector.js", "text/javascript; charset=utf-8"),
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
