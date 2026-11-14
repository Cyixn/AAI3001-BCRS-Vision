"""Local, experimental camera preview for the unapproved Deposit Mark model."""

from __future__ import annotations

import argparse
import io
import json
import math
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path

from PIL import Image, UnidentifiedImageError


def unrotate_box(box: list[float], angle: int, width: int, height: int) -> list[float]:
    """Map a box on a PIL-rotated image back to the original frame."""
    x1, y1, x2, y2 = box
    if angle == 90:
        return [width - y2, x1, width - y1, x2]
    if angle == 270:
        return [y1, height - x2, y2, height - x1]
    if angle == 0:
        return box
    if angle in (45, 315):
        radians = math.radians(angle)
        cosine, sine = math.cos(radians), math.sin(radians)
        rotated_width, rotated_height = Image.new("1", (width, height)).rotate(angle, expand=True).size
        corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        mapped = [(width / 2 + cosine * (x - rotated_width / 2) - sine * (y - rotated_height / 2),
                   height / 2 + sine * (x - rotated_width / 2) + cosine * (y - rotated_height / 2))
                  for x, y in corners]
        return [max(0, min(x for x, _ in mapped)), max(0, min(y for _, y in mapped)),
                min(width, max(x for x, _ in mapped)), min(height, max(y for _, y in mapped))]
    raise ValueError(f"Unsupported rotation: {angle}")


class MarkPreview:
    def __init__(self, weights: Path, confidence: float = 0.25, input_size: int = 960,
                 rotated_fallback: bool = False, split_fallback: bool = False, device: str = "cpu",
                 min_input_size: int | None = None):
        if not weights.is_file():
            raise FileNotFoundError(weights)
        if not 0 < confidence <= 1:
            raise ValueError("confidence must be in (0, 1]")
        from ultralytics import YOLO

        self.model = YOLO(str(weights.resolve()))
        self.confidence = confidence
        self.input_size = input_size
        self.rotated_fallback = rotated_fallback
        self.split_fallback = split_fallback
        self.device = device
        self.min_input_size = min_input_size
        self.name = weights.name
        self.lock = threading.Lock()

    def _size(self, image: Image.Image) -> int:
        """Input size for one image. With min_input_size set, a small crop (a distant
        container) is not blown up to input_size: heavy upscaling blurs a small mark
        past recognition (docs/experiments/mark-distance-2026-11-14.md)."""
        if self.min_input_size is None:
            return self.input_size
        native = 32 * math.ceil(max(image.size) / 32)
        return min(self.input_size, max(self.min_input_size, native))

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
            result = self.model.predict(image, imgsz=self._size(image), conf=self.confidence,
                                        device=self.device, verbose=False)[0]
            marks = [{"bbox_xyxy": [round(float(x), 1) for x in box.xyxy[0].tolist()],
                      "confidence": round(float(box.conf.item()), 4)}
                     for box in result.boxes]
            retried = False
            if self.rotated_fallback and max((m['confidence'] for m in marks), default=0) < .75:
                retried = True
                for angle in (90, 270):
                    rotated = self.model.predict(
                        image.rotate(angle, expand=True), imgsz=self._size(image),
                        conf=max(self.confidence, 0.4), device=self.device, verbose=False,
                    )[0]
                    for box in rotated.boxes:
                        mapped = unrotate_box(
                            [float(x) for x in box.xyxy[0].tolist()], angle, width, height,
                        )
                        marks.append({"bbox_xyxy": [round(x, 1) for x in mapped],
                                      "confidence": round(float(box.conf.item()), 4)})
            if self.split_fallback and max((m['confidence'] for m in marks), default=0) < .75:
                # A distant mark covers few pixels. Each overlapping half of the
                # crop reaches the model about 1.7x larger.
                retried = True
                tall = height >= width
                side = height if tall else width
                for start, end in ((0, round(.6 * side)), (round(.4 * side), side)):
                    region = (0, start, width, end) if tall else (start, 0, end, height)
                    # Same input size as the whole crop, so each half is zoomed in.
                    half = self.model.predict(image.crop(region), imgsz=self._size(image), conf=self.confidence,
                                              device=self.device, verbose=False)[0]
                    for box in half.boxes:
                        x1, y1, x2, y2 = [float(x) for x in box.xyxy[0].tolist()]
                        mapped = [x1 + region[0], y1 + region[1], x2 + region[0], y2 + region[1]]
                        marks.append({"bbox_xyxy": [round(x, 1) for x in mapped],
                                      "confidence": round(float(box.conf.item()), 4)})
            if retried:
                marks.sort(key=lambda item: item["confidence"], reverse=True)
                # Keep the best observation of a logo after the retries.
                kept = []
                for mark in marks:
                    a = mark['bbox_xyxy']
                    def overlap(prior):
                        b = prior['bbox_xyxy']
                        intersection = max(0, min(a[2],b[2])-max(a[0],b[0])) * max(0,min(a[3],b[3])-max(a[1],b[1]))
                        return intersection / max(1, (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1])-intersection)
                    if not any(overlap(p) > .4 for p in kept):
                        kept.append(mark)
                marks = kept
        return {"width": width, "height": height,
                "inference_ms": round(1000 * (time.perf_counter() - started), 1),
                "marks": marks}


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
