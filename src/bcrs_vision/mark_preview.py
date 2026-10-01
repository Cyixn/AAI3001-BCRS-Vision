"""Local, experimental camera preview for the unapproved Deposit Mark model."""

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

from PIL import Image, UnidentifiedImageError


class MarkPreview:
    def __init__(self, weights: Path, confidence: float = 0.25):
        if not weights.is_file():
            raise FileNotFoundError(weights)
        if not 0 < confidence <= 1:
            raise ValueError("confidence must be in (0, 1]")
        from ultralytics import YOLO

        self.model = YOLO(str(weights.resolve()))
        self.confidence = confidence
        self.name = weights.name
        self.lock = threading.Lock()

    def predict(self, content: bytes) -> dict:
        try:
            with Image.open(io.BytesIO(content)) as opened:
                opened.load()
                image = opened.convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ValueError("Upload a readable image") from exc
        width, height = image.size
        if width < 16 or height < 16 or width * height > 50_000_000:
            raise ValueError("Image dimensions are outside the supported range")
        started = time.perf_counter()
        with self.lock:
            result = self.model.predict(image, imgsz=960, conf=self.confidence,
                                        device="cpu", verbose=False)[0]
        return {"width": width, "height": height,
                "inference_ms": round(1000 * (time.perf_counter() - started), 1),
                "marks": [{"bbox_xyxy": [round(float(x), 1) for x in box.xyxy[0].tolist()],
                           "confidence": round(float(box.conf.item()), 4)}
                          for box in result.boxes]}


def make_handler(preview: MarkPreview) -> type[BaseHTTPRequestHandler]:
    web = files("bcrs_vision").joinpath("mark_preview_web")
    assets = {"/": ("index.html", "text/html; charset=utf-8"),
              "/app.js": ("app.js", "text/javascript; charset=utf-8"),
              "/style.css": ("style.css", "text/css; charset=utf-8")}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/api/health":
                self.send_data(HTTPStatus.OK, json.dumps({"status": "ready", "model": preview.name,
                                                         "confidence": preview.confidence}).encode(),
                               "application/json")
            elif self.path in assets:
                name, mime = assets[self.path]
                self.send_data(HTTPStatus.OK, web.joinpath(name).read_bytes(), mime)
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if self.path != "/api/mark-preview":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            try:
                if self.headers.get("Content-Type", "").split(";", 1)[0] not in {
                    "image/jpeg", "image/png", "image/webp"
                }:
                    raise ValueError("Upload a JPEG, PNG, or WebP image")
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 20 * 1024 * 1024:
                    raise ValueError("Image must be under 20 MB")
                payload = preview.predict(self.rfile.read(size))
                self.send_data(HTTPStatus.OK, json.dumps(payload).encode(), "application/json")
            except ValueError as exc:
                self.send_data(HTTPStatus.BAD_REQUEST, json.dumps({"error": str(exc)}).encode(), "application/json")
            except Exception:
                self.send_data(HTTPStatus.INTERNAL_SERVER_ERROR,
                               b'{"error":"Mark preview failed; check the local server output"}',
                               "application/json")

        def send_data(self, status: HTTPStatus, data: bytes, mime: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' blob:; media-src blob:; style-src 'self'; script-src 'self'; connect-src 'self'")
            self.end_headers()
            self.wfile.write(data)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8771)
    parser.add_argument("--confidence", type=float, default=0.25)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(
        MarkPreview(args.weights, args.confidence)
    )) as server:
        print(f"Experimental mark preview: http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
