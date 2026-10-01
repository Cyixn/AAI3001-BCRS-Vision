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

from bcrs_vision.product_catalog import load_product_catalog, match_barcodes


ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}
DEFAULT_MAX_UPLOAD_BYTES = 20 * 1024 * 1024


class Detector(Protocol):
    model_name: str

    def predict(self, image_bytes: bytes, *, fast: bool = False) -> dict[str, Any]: ...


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
        import cv2
        face_weights = files("bcrs_vision").joinpath("models/face_detection_yunet_2023mar.onnx")
        if not face_weights.is_file():
            raise FileNotFoundError(
                "The YuNet face-filter asset is missing. From a source checkout, "
                "run python scripts/fetch_yunet.py before starting the detector."
            )
        self._face_detector = cv2.FaceDetectorYN.create(
            str(face_weights), "", (320, 320), score_threshold=0.75, nms_threshold=0.3,
        )
        self._device = device
        self._confidence = confidence
        self._lock = threading.Lock()
        self.model_name = weights.name

    def predict(self, image_bytes: bytes, *, fast: bool = False) -> dict[str, Any]:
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

        frame_analysis = _analyse_frame(image, fast=fast)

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
        displayed = _barcode_matched_detections(detections, frame_analysis["barcodes"])
        if displayed and any(not _encloses_barcode(item, frame_analysis["barcodes"]) for item in displayed):
            with self._lock:
                faces = _detect_faces(image, self._face_detector)
            displayed = _exclude_face_boxes(displayed, faces, frame_analysis["barcodes"])
        return {
            "width": width,
            "height": height,
            "detections": displayed,
            "suppressed_detections": len(detections) - len(displayed),
            "inference_ms": round(elapsed_ms, 1),
            **frame_analysis,
        }


def _barcode_matched_detections(
    detections: list[dict[str, Any]], barcodes: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """For one decoded item, display only the container enclosing its barcode.

    A scanner session is limited to one physical item. This association is
    useful when a background object, including a face, receives a weaker
    bottle prediction. Without a unique localized barcode we leave the raw
    detections visible rather than claim an uncertain association.
    """
    values = {str(item.get("value")) for item in barcodes if item.get("value")}
    if len(values) != 1:
        return detections
    matched = []
    for item in barcodes:
        if not item.get("value") or not item.get("bbox_xyxy"):
            continue
        x1, y1, x2, y2 = item["bbox_xyxy"]
        center = ((x1 + x2) / 2, (y1 + y2) / 2)
        for detection in detections:
            left, top, right, bottom = detection["bbox_xyxy"]
            if left <= center[0] <= right and top <= center[1] <= bottom:
                matched.append(detection)
    if not matched:
        return detections
    return [max(matched, key=lambda item: item["confidence"])]


def _encloses_barcode(detection: dict[str, Any], barcodes: list[dict[str, Any]]) -> bool:
    left, top, right, bottom = detection["bbox_xyxy"]
    for barcode in barcodes:
        box = barcode.get("bbox_xyxy")
        if not barcode.get("value") or not box:
            continue
        x1, y1, x2, y2 = box
        if left <= (x1 + x2) / 2 <= right and top <= (y1 + y2) / 2 <= bottom:
            return True
    return False


def _detect_faces(image: Any, detector: Any) -> list[list[float]]:
    """Locate faces in image coordinates using the small bundled YuNet model."""
    import cv2
    import numpy as np

    scale = min(1.0, 640 / max(image.size))
    pixels = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    if scale < 1:
        pixels = cv2.resize(pixels, (round(image.width * scale), round(image.height * scale)))
    detector.setInputSize((pixels.shape[1], pixels.shape[0]))
    _, faces = detector.detect(pixels)
    if faces is None:
        return []
    return [[float(x / scale), float(y / scale), float((x + w) / scale),
             float((y + h) / scale)] for x, y, w, h in faces[:, :4]]


def _exclude_face_boxes(
    detections: list[dict[str, Any]], faces: list[list[float]],
    barcodes: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Drop a supposed container that largely consists of a detected face."""
    kept = []
    for detection in detections:
        if _encloses_barcode(detection, barcodes):
            kept.append(detection)
            continue
        left, top, right, bottom = detection["bbox_xyxy"]
        area = max(0, right - left) * max(0, bottom - top)
        face_dominates = False
        for fx1, fy1, fx2, fy2 in faces:
            face_area = max(0, fx2 - fx1) * max(0, fy2 - fy1)
            overlap = max(0, min(right, fx2) - max(left, fx1)) * max(
                0, min(bottom, fy2) - max(top, fy1)
            )
            if area and face_area and overlap / face_area >= 0.8 and overlap / area >= 0.25:
                face_dominates = True
                break
        if not face_dominates:
            kept.append(detection)
    return kept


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


def _decode_zxing(image: Any) -> list[dict[str, Any]]:
    """Decode conventional 1-D codes, preserving image-space bounds."""
    try:
        import zxingcpp
    except ImportError:  # OpenCV remains a fallback when the optional extra is absent.
        return []

    accepted = {"EAN_13", "EAN_8", "UPC_A", "UPC_E", "CODE_128", "CODE_39", "ITF"}
    found: list[dict[str, Any]] = []
    for item in zxingcpp.read_barcodes(image):
        kind = str(item.format).upper().replace("-", "_").replace(" ", "_")
        if not item.valid or not item.text or kind not in accepted:
            continue
        corners = [item.position.top_left, item.position.top_right,
                   item.position.bottom_right, item.position.bottom_left]
        xs = [max(0, min(image.width, float(point.x))) for point in corners]
        ys = [max(0, min(image.height, float(point.y))) for point in corners]
        found.append({"value": item.text, "type": kind,
                      "bbox_xyxy": [min(xs), min(ys), max(xs), max(ys)]})
    return found


def _expand_scan_strip(box: list[float], width: int, height: int) -> list[float]:
    """Give a narrow ZXing scan strip an approximate visible barcode region."""
    x1, y1, x2, y2 = box
    box_width, box_height = x2 - x1, y2 - y1
    if box_height > 2.5 * box_width:
        pad = 0.3 * box_height
        return [max(0, x1 - pad), max(0, y1 - 0.1 * box_height),
                min(width, x2 + pad), min(height, y2 + 0.1 * box_height)]
    if box_width > 2.5 * box_height:
        pad = 0.3 * box_width
        return [max(0, x1 - 0.1 * box_width), max(0, y1 - pad),
                min(width, x2 + 0.1 * box_width), min(height, y2 + pad)]
    return box


def _analyse_frame(image: Any, *, fast: bool = False) -> dict[str, Any]:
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

    barcodes = _decode_zxing(image)
    zxing_found = bool(barcodes)
    localized_values: set[str] = set()
    try:
        detector = cv2.barcode_BarcodeDetector()
        # OpenCV usually localizes the whole barcode, while ZXing may return
        # only a narrow strip through the bars. Match by decoded value before
        # replacing a ZXing box so unrelated codes cannot move the overlay.
        def candidates():
            yield cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), 1, None
            if fast:
                return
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
                box = [min(xs), min(ys), max(xs), max(ys)]
                match = next((item for item in barcodes if item["value"] == value), None)
                if match:
                    match["bbox_xyxy"] = box
                    localized_values.add(str(value))
                elif not zxing_found:
                    barcodes.append({"value": str(value), "type": str(barcode_types[index]), "bbox_xyxy": box})
            if barcodes:
                break
    except cv2.error:
        pass
    for item in barcodes:
        if item["value"] not in localized_values and zxing_found:
            item["bbox_xyxy"] = _expand_scan_strip(item["bbox_xyxy"], image.width, image.height)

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
    detector: Detector, *, max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
    product_catalog: dict[str, dict[str, Any]] | None = None,
) -> type[BaseHTTPRequestHandler]:
    product_catalog = product_catalog or {}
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
                    {"status": "ready", "model": detector.model_name, "catalog_products": len(product_catalog)},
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
                fast = self.path.partition("?")[2] == "mode=live"
                result = detector.predict(self.rfile.read(length), fast=fast)
                result["product_matches"] = match_barcodes(result.get("barcodes", []), product_catalog)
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
    parser.add_argument("--product-catalog", type=Path, help="Optional photo-checked product-volume JSON catalog")
    args = parser.parse_args(argv)
    detector = UltralyticsDetector(
        args.weights,
        device=args.device,
        confidence=args.confidence,
    )
    handler = make_handler(detector, product_catalog=load_product_catalog(args.product_catalog))
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"Detector app: http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
