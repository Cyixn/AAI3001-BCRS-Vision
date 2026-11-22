"""Local upload and continuous-camera application for a trained detector."""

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
from typing import Any, Protocol, Sequence
from urllib.parse import parse_qs, unquote

from bcrs_vision.product_catalog import load_product_catalog, match_barcodes
from bcrs_vision.mark_preview import MarkPreview, unrotate_box


ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}
DEFAULT_MAX_UPLOAD_BYTES = 20 * 1024 * 1024
DEFAULT_BULK_IMGSZ = 960
BULK_IMGSZ_CHOICES = (640, 960, 1280)
REPO_ROOT = Path(__file__).resolve().parents[2]


def manifest_weights(role: str, root: Path = REPO_ROOT) -> Path:
    """The model listed for this role in configs/runtime-models.json."""
    manifest = json.loads((root / "configs" / "runtime-models.json").read_text(encoding="utf-8"))
    path = next(m["path"] for m in manifest["models"] if m["role"] == role)
    return root / path


class Detector(Protocol):
    model_name: str

    def predict(self, image_bytes: bytes, *, fast: bool = False, bulk: bool = False, focus: Sequence[float] | None = None, search: int | None = None) -> dict[str, Any]: ...


class UltralyticsDetector:
    """One loaded Ultralytics model shared by local HTTP requests."""

    def __init__(self, weights: Path, *, device: str = "0", confidence: float = 0.10,
                 display_confidence: float = 0.10, bulk_imgsz: int = DEFAULT_BULK_IMGSZ,
                 diagnostics: bool = False, box_type: Path | None = None, still_views: bool = True):
        if not weights.is_file():
            raise FileNotFoundError(f"Detector weights not found: {weights}")
        if not 0 < confidence <= 1:
            raise ValueError("confidence must be greater than 0 and at most 1")
        if not 0 < display_confidence <= 1:
            raise ValueError("display_confidence must be greater than 0 and at most 1")
        if bulk_imgsz not in BULK_IMGSZ_CHOICES:
            raise ValueError("bulk_imgsz must be 640, 960 or 1280")
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                'Detector dependencies are missing. Install with: pip install -e ".[train]"'
            ) from exc
        self._model = YOLO(str(weights.resolve()))
        # A hand class only teaches the model what is not a container: its boxes are never
        # predicted here. Two-class models keep every class.
        self._classes = [i for i, name in self._model.names.items() if name != "hand"]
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
        self._display_confidence = display_confidence
        self._bulk_imgsz = bulk_imgsz
        self._diagnostics = diagnostics
        # Optional per-box can/bottle check (box_type.py).
        if box_type is not None:
            from bcrs_vision.box_type import BoxType
            self._box_type = BoxType(box_type)
        else:
            self._box_type = None
        # False: full still scans skip the 38 discovery views; live frames keep their one view.
        self._still_views = still_views
        self._lock = threading.Lock()
        self.model_name = weights.name

    def predict(self, image_bytes: bytes, *, fast: bool = False, bulk: bool = False, focus: Sequence[float] | None = None, search: int | None = None) -> dict[str, Any]:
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
        discovery_views = _discovery_views(width, height) if bulk and (fast or self._still_views) else []

        started = time.perf_counter()
        stages = {} if self._diagnostics else None
        full_frame_imgsz = self._bulk_imgsz if bulk else 640
        def record_stage(name, boxes):
            if stages is not None:
                stages[name] = [{key: item[key] for key in ("class_name", "confidence", "bbox_xyxy",
                                                            "search_view", "focused_view", "refined_view")
                                 if key in item} for item in boxes]
        frame_analysis = _analyse_frame(image, fast=fast or bulk, boxes_only=fast and bulk)
        view_indices = {}
        with self._lock:
            faces = _detect_faces(image, self._face_detector)
            result = self._model.predict(
                source=image,
                imgsz=full_frame_imgsz,
                conf=self._confidence,
                device=self._device,
                verbose=False, classes=self._classes,
            )[0]
            predictions = [(box, 0, (0, 0), (width, height), (0, 0)) for box in result.boxes]
            upright_candidates = [
                {"bbox_xyxy": [float(value) for value in box.xyxy[0].tolist()],
                 "class_name": str(result.names[int(box.cls.item())]),
                 "confidence": float(box.conf.item())}
                for box in result.boxes
            ]
            record_stage("full_frame", upright_candidates)
            needs_rotated_view = _needs_rotated_view(
                upright_candidates, faces, frame_analysis["barcodes"],
            )
            regions = frame_analysis.get("barcode_regions", [])
            angled_views = _angled_barcode_views(regions, width, height) if (
                needs_rotated_view and (not bulk or not fast and len(upright_candidates) <= 1)) else []
            for angle, tile in angled_views:
                rotated_image = image.rotate(angle, expand=True)
                recovered = self._model.predict(
                    source=rotated_image.crop(tile), conf=self._confidence,
                    device=self._device, verbose=False, classes=self._classes,
                )[0]
                predictions.extend((box, angle, (0, 0), (width, height), tile[:2])
                                   for box in recovered.boxes
                                   if _complete_tile_box(box.xyxy[0].tolist(), tile,
                                                         rotated_image.width, rotated_image.height))
                # Stop once a strong proposal also encloses the located bars.
                if any(float(box.conf.item()) >= 0.5 and _covers_region(
                    unrotate_box([float(v) + tile[i % 2]
                                  for i, v in enumerate(box.xyxy[0].tolist())],
                                 angle, width, height), regions[0]["bbox_xyxy"])
                       for box in recovered.boxes):
                    break
            barcode_crop = _barcode_refinement_crop(
                frame_analysis.get("barcode_regions", []), faces, width, height,
            ) if needs_rotated_view and not bulk and not angled_views else None
            if not bulk and needs_rotated_view and barcode_crop is None and not angled_views:
                for angle in (90, 270):
                    rotated = self._model.predict(
                        source=image.rotate(angle, expand=True),
                        conf=max(0.07, self._confidence * 0.7),
                        device=self._device, verbose=False, classes=self._classes,
                    )[0]
                    predictions.extend((box, angle, (0, 0), (width, height), (0, 0)) for box in rotated.boxes)
            refinement = None if bulk or angled_views else barcode_crop or _select_refinement_crop(
                result.boxes, faces, width, height,
            )
            if bulk and (not fast or search is not None):
                views = discovery_views
                if fast:
                    views = [views[search % len(views)]]
                for view_index, (angle, tile) in enumerate(views):
                    crop_image = image.crop(tile)
                    tiled = self._model.predict(source=crop_image.rotate(angle, expand=True), imgsz=640,
                                                conf=max(.30, self._confidence),
                                                device=self._device, verbose=False, classes=self._classes)[0]
                    for box in tiled.boxes:
                        local = unrotate_box(box.xyxy[0].tolist(), angle, *crop_image.size)
                        # Quarter-turn discovery must outline an elongated bottle,
                        # not a wide hand/background proposal enclosing the bottle.
                        raw = box.xyxy[0].tolist()
                        if angle and tiled.names[int(box.cls.item())] == 'plastic_bottle' and raw[2]-raw[0] > .75*(raw[3]-raw[1]):
                            continue
                        # A full sweep's overlapping views see an item cut here
                        # whole elsewhere. A live request runs one view, which may
                        # be the only one holding a sideways bottle's full length.
                        if _complete_tile_box(local, tile, width, height,
                                              margin_fraction=0 if fast else .03):
                            predictions.append((box, angle, tile[:2], crop_image.size, (0, 0)))
                            view_indices[id(box)] = search % len(discovery_views) if fast else view_index
            if refinement is not None:
                left, top, right, bottom = refinement
                crop_image = image.crop(refinement)
                refined = self._model.predict(
                    source=crop_image, conf=self._confidence,
                    device=self._device, verbose=False, classes=self._classes,
                )[0]
                refined_predictions = [(box, 0) for box in refined.boxes]
                if barcode_crop and not refined_predictions:
                    for angle in (90, 270):
                        rotated = self._model.predict(
                            source=crop_image.rotate(angle, expand=True), conf=self._confidence,
                            device=self._device, verbose=False, classes=self._classes,
                        )[0]
                        refined_predictions.extend((box, angle) for box in rotated.boxes)
                source_box = ([float(value) for value in max(
                    result.boxes, key=lambda box: float(box.conf.item()),
                ).xyxy[0].tolist()] if result.boxes else list(refinement))
                for box, angle in refined_predictions:
                    rx1, ry1, rx2, ry2 = unrotate_box(
                        [float(value) for value in box.xyxy[0].tolist()], angle,
                        crop_image.width, crop_image.height,
                    )
                    center = ((rx1 + rx2) / 2 + left, (ry1 + ry2) / 2 + top)
                    margin = 0.1 * max(1, source_box[2] - source_box[0])
                    related = (source_box[0] - margin <= center[0] <= source_box[2] + margin and
                               source_box[1] - margin <= center[1] <= source_box[3] + margin)
                    face_side = any(
                        source_box[0] <= (fx1 + fx2) / 2 <= source_box[2] and
                        (center[0] > fx2 and left > (fx1 + fx2) / 2 or
                         center[0] < fx1 and right < (fx1 + fx2) / 2)
                        for fx1, _, fx2, _ in faces
                    )
                    barcode_related = barcode_crop and any(
                        rx1 + left <= (p["bbox_xyxy"][0] + p["bbox_xyxy"][2]) / 2 <= rx2 + left and
                        ry1 + top <= (p["bbox_xyxy"][1] + p["bbox_xyxy"][3]) / 2 <= ry2 + top
                        for p in frame_analysis.get("barcode_regions", [])
                    )
                    if related or face_side or barcode_related:
                        predictions.append((box, angle, (left, top), crop_image.size, (0, 0)))
        names = result.names
        detections: list[dict[str, Any]] = []
        for box, angle, offset, source_size, rotated_offset in predictions:
            class_id = int(box.cls.item())
            coordinates = [float(value) + rotated_offset[index % 2]
                           for index, value in enumerate(box.xyxy[0].tolist())]
            polygon = _unrotate_polygon(coordinates, angle, *source_size) if angle in (45, 315) else None
            coordinates = unrotate_box(coordinates, angle, *source_size)
            coordinates = [round(value + offset[index % 2], 2)
                           for index, value in enumerate(coordinates)]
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
                    **({"focused_view": True} if bulk and (angle or source_size != (width, height)) else {}),
                    **({"search_view": view_indices[id(box)]} if id(box) in view_indices else {}),
                    **({"polygon_xy": [[round(x + offset[0], 2), round(y + offset[1], 2)]
                                        for x, y in polygon]} if polygon else {}),
                }
            )
        detections.sort(key=lambda item: item["confidence"], reverse=True)
        record_stage("mapped_candidates", detections)
        # In single-item mode, located bars constrain geometry even before decode.
        # Do this before compact-box suppression, which can otherwise prefer a hand.
        candidates = (_located_barcode_candidates(detections, regions)
                      if not bulk or angled_views and len(upright_candidates) <= 1 else detections)
        visible = _exclude_face_boxes(candidates, faces, frame_analysis["barcodes"],
                                     regions if not bulk or angled_views else [])
        visible = _prefer_face_free_container(visible, faces, frame_analysis["barcodes"])
        record_stage("face_filtered", visible)
        if bulk and (not fast or focus is not None):
            # Only revisit spatially distinct, face-filtered weak proposals.
            # Native crops recover scale without weakening the display threshold.
            proposals = _deduplicate_container_boxes(visible, threshold=0.5, merge_fragments=True)
            if fast:
                focus_box = [v * (width if i % 2 == 0 else height) for i,v in enumerate(focus)]
                # The hint selects pixels only; it is never a detection. A strong
                # full-frame proposal already covering it needs no extra pass.
                proposals = [] if any(p["confidence"] >= .6 and
                    _box_iou(p["bbox_xyxy"], focus_box) >= .5 for p in visible) else [
                    {"bbox_xyxy": focus_box, "confidence": .4}]
            with self._lock:
                for proposal in [p for p in proposals if 0.2 <= p["confidence"] < 0.6][:4]:
                    x1, y1, x2, y2 = proposal["bbox_xyxy"]
                    pad_x, pad_y = (x2 - x1) * 0.12, (y2 - y1) * 0.06
                    tile = (max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y)),
                            min(width, int(x2 + pad_x)), min(height, int(y2 + pad_y)))
                    if tile[2] - tile[0] < 16 or tile[3] - tile[1] < 16:
                        continue
                    crop_image = image.crop(tile)
                    angles = (90, 270) if crop_image.width > 1.2 * crop_image.height else (0,)
                    for angle in angles:
                        refined = self._model.predict(source=crop_image.rotate(angle, expand=True), imgsz=640,
                            conf=max(self._confidence, 0.30), device=self._device, verbose=False, classes=self._classes)[0]
                        for box in refined.boxes:
                            local = unrotate_box([float(v) for v in box.xyxy[0].tolist()], angle, *crop_image.size)
                            if not _complete_tile_box(local, tile, width, height):
                                continue
                            coordinates = [round(v + tile[i % 2], 2) for i, v in enumerate(local)]
                            center = ((coordinates[0] + coordinates[2]) / 2,
                                      (coordinates[1] + coordinates[3]) / 2)
                            if not (x1 <= center[0] <= x2 and y1 <= center[1] <= y2):
                                continue
                            visible.append({"class_id": int(box.cls.item()),
                                "class_name": str(refined.names[int(box.cls.item())]),
                                "confidence": round(float(box.conf.item()), 6),
                                "bbox_xyxy": coordinates,
                                "appearance_hash": _average_hash(image.crop(coordinates)),
                                "focused_view": True, "refined_view": True,
                                **({"search_view": proposal["search_view"]} if "search_view" in proposal else {})})
                        if refined.boxes:
                            break
            visible = _exclude_face_boxes(visible, faces, frame_analysis["barcodes"],
                                          regions if angled_views else [])
        record_stage("refined", visible)
        displayed = _deduplicate_container_boxes(
            visible, merge_fragments=bulk, threshold=0.5 if bulk else 0.3 if needs_rotated_view or refinement else 0.5,
            prefer_compact=not bulk and (needs_rotated_view or refinement is not None),
        )
        if not bulk:
            displayed = _barcode_matched_detections(displayed, frame_analysis["barcodes"])
        record_stage("merged", displayed)
        # Low-score proposals can guide refinement, but are not presented as
        # confidently found objects. This trades recall for fewer false boxes.
        display_floor = max(0.30, self._display_confidence) if bulk else self._display_confidence
        displayed = [item for item in displayed if item["confidence"] >= display_floor]
        # Single mode only: in piles the check turns bottles into cans (balanced-retrain-2026-11-06.md).
        if self._box_type is not None and displayed and not bulk:
            from bcrs_vision.box_type import recheck_classes
            probabilities = self._box_type.check(image, [d["bbox_xyxy"] for d in displayed])
            displayed = recheck_classes(displayed, probabilities, self._box_type.threshold)
        record_stage("displayed", displayed)

        return {
            "width": width,
            "height": height,
            "detections": displayed,
            "suppressed_detections": len(detections) - len(displayed),
            "inference_ms": round((time.perf_counter() - started) * 1000, 1),
            **({"search_views": len(discovery_views),
                "search_regions": [[round(v/(width if i%2==0 else height),6) for i,v in enumerate(tile)]
                                   for _,tile in discovery_views]} if bulk else {}),
            **({"diagnostics": {"bulk": bulk, "fast": fast,
                 "full_frame_imgsz": full_frame_imgsz,
                 "proposal_confidence": self._confidence, "display_confidence": display_floor,
                 "counts": {name: len(boxes) for name, boxes in stages.items()},
                 "stages": stages}} if stages is not None else {}),
            **frame_analysis,
        }


def _box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    overlap = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    area = lambda x: max(0, x[2]-x[0]) * max(0, x[3]-x[1])
    return overlap / max(1, area(a)+area(b)-overlap)


def _view_of(item: dict[str, Any]) -> tuple:
    """Which model call produced a box: the full frame, a discovery view, or a native-crop recheck."""
    if item.get("refined_view"):
        return ("refined", item.get("search_view"))
    if "search_view" in item:
        return ("search", item["search_view"])
    return ("focused",) if item.get("focused_view") else ("full",)


def _view_support(detection: dict[str, Any], candidates: list[dict[str, Any]], min_iou: float = 0.3) -> int:
    """Distinct views with a box of either class overlapping this one (its own view included)."""
    return len({_view_of(c) for c in candidates if _box_iou(c["bbox_xyxy"], detection["bbox_xyxy"]) >= min_iou})


def _complete_tile_box(box: list[float], tile: tuple[int, int, int, int],
                       width: int, height: int, margin_fraction: float = 0) -> bool:
    """Reject a crop-truncated item so two tile fragments are not counted twice.

    margin_fraction widens the cut-edge margin to a share of the tile side:
    models rarely draw a cut-off item's box exactly on the cut.
    """
    left, top, right, bottom = tile
    x1, y1, x2, y2 = box
    margin_x = max(4, margin_fraction * (right - left))
    margin_y = max(4, margin_fraction * (bottom - top))
    return not (left > 0 and x1 < margin_x or top > 0 and y1 < margin_y or
                right < width and x2 > right - left - margin_x or
                bottom < height and y2 > bottom - top - margin_y)


def _container_tiles(width: int, height: int) -> list[tuple[int, int, int, int]]:
    """Overlapping square views preserve detail in wide batch scenes."""
    side = min(width, height)
    if max(width, height) <= side * 1.1:
        return []
    extent = max(width, height) - side
    starts = sorted({0, extent // 2, extent})
    return [(x, 0, x + side, height) for x in starts] if width > height else [
        (0, y, width, y + side) for y in starts]


def _discovery_views(width: int, height: int) -> list[tuple[int, tuple[int, int, int, int]]]:
    """Quarter turns plus tall and wide crops at the scale of table samples.

    Live requests select one view; stills inspect all. No crop is itself a box.
    """
    whole = (0, 0, width, height)
    side = min(width, height)
    tile_width, tile_height = max(16, round(side*.45)), max(16, round(side*.65))
    columns = max(2, math.ceil((width-tile_width)/(tile_width*.6))+1)
    rows = max(3, math.ceil((height-tile_height)/(tile_height*.6))+1)
    xs = sorted({round(i*(width-tile_width)/(columns-1)) for i in range(columns)})
    ys = sorted({round(i*(height-tile_height)/(rows-1)) for i in range(rows)})
    # Wide native crops preserve a sideways bottle's full length. Rotating a
    # whole camera image alone still shrinks table-sized bottles too much.
    wide_width, wide_height = max(16, round(side*.85)), max(16, round(side*.5))
    wide_columns = max(2, math.ceil((width-wide_width)/(wide_width*.5))+1)
    wide_rows = max(3, math.ceil((height-wide_height)/(wide_height*.5))+1)
    wx = sorted({round(i*(width-wide_width)/(wide_columns-1)) for i in range(wide_columns)},
                key=lambda x: abs(x+wide_width/2-width/2))
    wy = sorted({round(i*(height-wide_height)/(wide_rows-1)) for i in range(wide_rows)},
                key=lambda y: abs(y+wide_height/2-height/2))
    wide_views = [(angle, (x,y,x+wide_width,y+wide_height))
                  for y in wy for x in wx for angle in (90,270)]
    tall_views = [(0, (x,y,x+tile_width,y+tile_height)) for x in xs for y in ys]
    # Alternate orientation coverage so a sideways sample doesn't wait behind
    # a complete upright-only sweep. Prioritize central wide views, then edges.
    native_views = []
    for i in range(max(len(tall_views),len(wide_views))):
        if i < len(wide_views):
            native_views.append(wide_views[i])
        if i < len(tall_views):
            native_views.append(tall_views[i])
    strips = [(0,0,width,round(height*.75)), (0,round(height*.25),width,height)]
    return [(90, whole), (270, whole)] + native_views + [(angle,tile) for tile in strips for angle in (90,270)]


def _unrotate_polygon(box: list[float], angle: int, width: int, height: int) -> list[list[float]]:
    """Preserve the detector's rotated rectangle for face-overlap filtering."""
    from PIL import Image
    rw, rh = Image.new("1", (width, height)).rotate(angle, expand=True).size
    cosine, sine = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    x1, y1, x2, y2 = box
    return [[width / 2 + cosine * (x - rw / 2) - sine * (y - rh / 2),
             height / 2 + sine * (x - rw / 2) + cosine * (y - rh / 2)]
            for x, y in ((x1, y1), (x2, y1), (x2, y2), (x1, y2))]


def _covers_region(box: list[float], region: list[float]) -> bool:
    """Require most of the bar region, rather than an edge touching its centre."""
    x1, y1, x2, y2 = region
    area = max(0, x2 - x1) * max(0, y2 - y1)
    overlap = max(0, min(box[2], x2) - max(box[0], x1)) * max(
        0, min(box[3], y2) - max(box[1], y1))
    return area > 0 and overlap / area >= 0.8


def _located_barcode_candidates(detections: list[dict[str, Any]],
                                regions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Omit weak unrelated guesses; located bars do not establish product identity."""
    if len(regions) != 1:
        return detections
    region = regions[0]["bbox_xyxy"]
    return [d for d in detections if d["confidence"] >= 0.5 or
            _covers_region(d["bbox_xyxy"], region)]


def _angled_barcode_views(regions: list[dict[str, Any]], width: int, height: int,
                          ) -> list[tuple[int, tuple[int, int, int, int]]]:
    """Two bounded search hypotheses along a diagonal label's axis.

    Align the located bar rectangle, then search on either side of it. Unlike
    a face-side strip, these views retain a tilted bottle crossing above a face.
    This is only a recovery proposal; YOLO must still detect the container.
    """
    from PIL import Image
    if len(regions) != 1 or len(regions[0].get("corners_xy", [])) != 4:
        return []
    points = regions[0]["corners_xy"]
    edges = [(points[(i + 1) % 4][0] - p[0], points[(i + 1) % 4][1] - p[1])
             for i, p in enumerate(points)]
    dx, dy = max(edges, key=lambda edge: edge[0] ** 2 + edge[1] ** 2)
    direction = math.degrees(math.atan2(dy, dx)) % 180
    if not (20 <= direction <= 70 or 110 <= direction <= 160):
        return []
    angle = 315 if direction < 90 else 45
    rw, rh = Image.new("1", (width, height)).rotate(angle, expand=True).size
    cosine, sine = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    cx = sum(p[0] for p in points) / 4 - width / 2
    cy = sum(p[1] for p in points) / 4 - height / 2
    x, y = cosine * cx + sine * cy + rw / 2, -sine * cx + cosine * cy + rh / 2
    side = min(width, height)
    left, right = max(0, int(x - 0.3 * side)), min(rw, int(x + 0.3 * side))
    return [(angle, (left, max(0, int(y - before * side)), right,
                     min(rh, int(y + after * side))))
            for before, after in ((0.9, 0.36), (0.36, 0.9))]


def _barcode_refinement_crop(
    regions: list[dict[str, Any]], faces: list[list[float]], width: int, height: int,
) -> tuple[int, int, int, int] | None:
    """Use located bars to choose a bottle search region when the model misses."""
    if not regions:
        return None
    x1, _, x2, _ = regions[0]["bbox_xyxy"]
    center = (x1 + x2) / 2
    for fx1, _, fx2, _ in faces:
        if center > fx2:
            return (max(0, int(fx2 - 0.08 * width)), 0, width, height)
        if center < fx1:
            return (0, 0, min(width, int(fx1 + 0.08 * width)), height)
    crop_width = 0.6 * width
    left = max(0, min(width - crop_width, center - crop_width / 2))
    return (int(left), 0, int(left + crop_width), height)


def _select_refinement_crop(
    boxes: Sequence[Any], faces: list[list[float]], width: int, height: int,
) -> tuple[int, int, int, int] | None:
    """Give one weak container proposal a closer look without changing the raw score."""
    if not boxes:
        return None
    lead = max(boxes, key=lambda box: float(box.conf.item()))
    if float(lead.conf.item()) >= 0.5:
        return None
    x1, y1, x2, y2 = [float(value) for value in lead.xyxy[0].tolist()]
    box_width = x2 - x1
    if box_width <= 0:
        return None
    for fx1, fy1, fx2, fy2 in faces:
        face_area = max(1, (fx2 - fx1) * (fy2 - fy1))
        overlap = max(0, min(x2, fx2) - max(x1, fx1)) * max(
            0, min(y2, fy2) - max(y1, fy1),
        )
        face_center = (fx1 + fx2) / 2
        if x1 <= face_center <= x2 and overlap / face_area >= 0.7:
            right_space = x2 - fx2
            left_space = fx1 - x1
            if max(right_space, left_space) < 0.18 * width:
                return None
            if right_space >= left_space and width - fx2 >= 0.25 * width:
                left = max(0, int(fx2 - 0.08 * width))
                return (left, 0, width, height)
            if fx1 >= 0.25 * width:
                right = min(width, int(fx1 + 0.08 * width))
                return (0, 0, right, height)
    crop_width = min(width * 0.72, max(width * 0.35, box_width * 1.9))
    if crop_width >= width * 0.9:
        return None
    center = (x1 + x2) / 2
    left = max(0, min(width - crop_width, center - crop_width / 2))
    return (int(left), 0, int(left + crop_width), height)


def _needs_rotated_view(
    upright: list[dict[str, Any]], faces: list[list[float]],
    barcodes: list[dict[str, Any]],
) -> bool:
    if not upright or max(item.get("confidence", 1) for item in upright) < 0.5:
        return True
    if any(
        item["bbox_xyxy"][2] - item["bbox_xyxy"][0] >
        1.2 * (item["bbox_xyxy"][3] - item["bbox_xyxy"][1])
        for item in upright
    ):
        return True
    return not _exclude_face_boxes(upright, faces, barcodes)


def _deduplicate_container_boxes(
    detections: list[dict[str, Any]], threshold: float = 0.5,
    prefer_compact: bool = False, merge_fragments: bool = False,
) -> list[dict[str, Any]]:
    """Keep one class prediction when two boxes outline essentially one item."""
    kept: list[dict[str, Any]] = []
    def rank(item: dict[str, Any]) -> float:
        x1, y1, x2, y2 = item["bbox_xyxy"]
        area = max(1, (x2 - x1) * (y2 - y1))
        return item["confidence"] / math.sqrt(area) if prefer_compact else item["confidence"]

    for detection in sorted(detections, key=rank, reverse=True):
        left, top, right, bottom = detection["bbox_xyxy"]
        area = max(0, right - left) * max(0, bottom - top)
        duplicate = False
        for index, prior in enumerate(kept):
            pleft, ptop, pright, pbottom = prior["bbox_xyxy"]
            other_area = max(0, pright - pleft) * max(0, pbottom - ptop)
            overlap = max(0, min(right, pright) - max(left, pleft)) * max(
                0, min(bottom, pbottom) - max(top, ptop)
            )
            # Tile/refinement views can return only the top half of an item.
            # IoU alone misses these: require near containment and aligned centres
            # across the narrow axis, so neighbouring bottles remain separate.
            narrow_x = min(right-left, pright-pleft)
            narrow_y = min(bottom-top, pbottom-ptop)
            aligned = (abs(left+right-pleft-pright)/2 <= .2*max(1,narrow_x)
                       if narrow_x < narrow_y else
                       abs(top+bottom-ptop-pbottom)/2 <= .2*max(1,narrow_y))
            same_axis = (right-left > bottom-top) == (pright-pleft > pbottom-ptop)
            comparable_width = max(min(right-left,bottom-top),min(pright-pleft,pbottom-ptop)) <= 1.5*max(1,min(narrow_x,narrow_y))
            # A weak scene-sized proposal must not swallow its stronger individual.
            # Crop views also wrap one item plus background off-centre and under
            # 3x its area, so neither size nor alignment is required here.
            oversized = (not comparable_width and
                         (detection['confidence']<prior['confidence'] if area>other_area else prior['confidence']<detection['confidence']))
            fragment = merge_fragments and (aligned and same_axis and comparable_width or oversized) and overlap / max(1, min(area, other_area)) >= .80
            iou = overlap / max(1, area + other_area - overlap)
            same_outline = not merge_fragments or same_axis and comparable_width and (aligned or iou>=.85)
            if (fragment or same_outline and iou >= threshold or
                    prefer_compact and overlap / max(1, min(area, other_area)) >= 0.85):
                # A crop may confidently label just one end. Preserve a credible
                # containing view instead of truncating the actual bottle to it.
                if (fragment and same_axis and comparable_width and area > other_area*1.25 and detection['confidence'] >= .30
                        and overlap / max(1,other_area) >= .90):
                    # Take the longer outline. If the classes disagree, take the
                    # label from the full frame, which classifies more reliably
                    # than crop views; failing that, from the stronger box.
                    label = detection if prior.get('focused_view') and not detection.get('focused_view') else prior
                    kept[index] = detection if label.get('class_name') == detection.get('class_name') else {
                        **detection, **{key: label[key] for key in
                                        ('class_id', 'class_name', 'confidence') if key in label}}
                duplicate = True
                break
        if not duplicate:
            kept.append(detection)
    return sorted(kept, key=lambda item: item["confidence"], reverse=True)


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
    barcodes: list[dict[str, Any]], regions: list[dict[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Drop a face-centred container guess, including a head-and-torso box."""
    kept = []
    for detection in detections:
        if _encloses_barcode(detection, barcodes) or (
            detection.get("confidence", 0) >= 0.5 and len(regions) == 1 and
            _covers_region(detection["bbox_xyxy"], regions[0]["bbox_xyxy"])
        ):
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
            face_center = ((fx1 + fx2) / 2, (fy1 + fy2) / 2)
            face_is_inside = left <= face_center[0] <= right and top <= face_center[1] <= bottom
            polygon = detection.get("polygon_xy")
            if polygon:
                import cv2
                import numpy as np
                outline = np.float32(polygon)
                face_outline = np.float32([[fx1, fy1], [fx2, fy1], [fx2, fy2], [fx1, fy2]])
                area = abs(cv2.contourArea(outline))
                overlap = cv2.intersectConvexConvex(outline, face_outline)[0]
                face_is_inside = cv2.pointPolygonTest(outline, face_center, False) >= 0
            horizontal_container = (right - left) > 2.2 * (bottom - top)
            face_dominates_horizontal_box = overlap / max(1, area) >= 0.22
            candidate_center_in_face = (fx1 <= (left + right) / 2 <= fx2 and
                                        fy1 <= (top + bottom) / 2 <= fy2)
            if (area and face_area and overlap / area >= 0.4 and candidate_center_in_face):
                face_dominates = True
                break
            if (area and face_area and face_is_inside and
                    overlap / face_area >= 0.7 and overlap / area >= 0.06 and
                    (not horizontal_container or face_dominates_horizontal_box)):
                face_dominates = True
                break
        if not face_dominates:
            kept.append(detection)
    return kept


def _prefer_face_free_container(
    detections: list[dict[str, Any]], faces: list[list[float]],
    barcodes: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """When a separate bottle is visible, omit a wide guess that also encloses a face.

    A horizontal bottle can genuinely cross a face, so the face overlap alone
    is insufficient. This rule requires a second, face-free container proposal.
    """
    if len(detections) < 2 or not faces:
        return detections

    def face_contaminated(item: dict[str, Any]) -> bool:
        x1, y1, x2, y2 = item["bbox_xyxy"]
        area = max(1, (x2 - x1) * (y2 - y1))
        for fx1, fy1, fx2, fy2 in faces:
            overlap = max(0, min(x2, fx2) - max(x1, fx1)) * max(
                0, min(y2, fy2) - max(y1, fy1),
            )
            face_center = ((fx1 + fx2) / 2, (fy1 + fy2) / 2)
            if (x1 <= face_center[0] <= x2 and y1 <= face_center[1] <= y2
                    and overlap / area >= 0.12):
                return True
        return False

    face_free = [item for item in detections if not face_contaminated(item)]
    if not face_free:
        return detections
    return [item for item in detections if not face_contaminated(item)
            or _encloses_barcode(item, barcodes)]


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


def _decode_zxing(image: Any, *, binarizer: Any = None) -> list[dict[str, Any]]:
    """Decode conventional 1-D codes, preserving image-space bounds."""
    try:
        import zxingcpp
    except ImportError:  # OpenCV remains a fallback when the optional extra is absent.
        return []

    accepted = {"EAN_13", "EAN_8", "UPC_A", "UPC_E", "CODE_128", "CODE_39", "ITF"}
    found: list[dict[str, Any]] = []
    options = {"binarizer": binarizer, "try_downscale": False} if binarizer is not None else {}
    for item in zxingcpp.read_barcodes(image, **options):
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


def _barcode_regions(image: Any) -> list[Any]:
    """Locate bar patterns even when their number cannot yet be decoded."""
    import cv2
    import numpy as np
    try:
        locator = cv2.barcode_BarcodeDetector()
        if not hasattr(locator, "detect"):
            return []
        pixels = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        # The locator is scale-sensitive. Half-size keeps fine label text from
        # competing with the coherent stripe pattern of an upright barcode.
        for scale in (0.5, 1.0):
            view = cv2.resize(pixels, None, fx=scale, fy=scale) if scale != 1 else pixels
            found, polygons = locator.detect(view)
            if found and polygons is not None:
                return [polygon / scale for polygon in polygons[:3]]
        return []
    except cv2.error:
        return []


def _region_box(polygon: Any) -> list[float]:
    return [float(polygon[:, 0].min()), float(polygon[:, 1].min()),
            float(polygon[:, 0].max()), float(polygon[:, 1].max())]


def _barcode_detail(image: Any, region: list[float] | None = None) -> dict[str, Any]:
    """Decode native camera pixels, then straighten and enlarge located bars.

    This runs in the independent detail request, not the live model loop.
    A located region alone never supplies a number or a product match.
    """
    import cv2
    import numpy as np
    from PIL import Image, ImageEnhance, ImageOps
    barcodes = _decode_zxing(image)
    polygons = [] if barcodes else _barcode_regions(image)
    crops = list(polygons)
    if not barcodes and region is not None:
        # A bar region found in the smaller detector frame can be missed by
        # OpenCV at native resolution. Retry those same pixels without making
        # a region hint into a decoded number.
        x1, y1, x2, y2 = region
        crops.append(np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]))
    for polygon in crops:
        center = polygon.mean(axis=0)
        padded = ((polygon - center) * 1.25 + center).astype("float32")
        width = max(16, round(float(np.linalg.norm(padded[1] - padded[0]))))
        height = max(16, round(float(np.linalg.norm(padded[2] - padded[1]))))
        target = np.float32([[0, 0], [width - 1, 0],
                             [width - 1, height - 1], [0, height - 1]])
        transform = cv2.getPerspectiveTransform(padded, target)
        pixels = cv2.warpPerspective(np.asarray(image), transform, (width, height),
                                    borderValue=(255, 255, 255))
        crop = Image.fromarray(pixels).convert("L")
        scale = min(4, max(1, 500 / max(width, height)))
        crop = crop.resize((round(width * scale), round(height * scale)), Image.Resampling.BICUBIC)
        # White margin supports guard bars near a crop edge. Retry thresholding
        # locally so small sideways codes do not depend on whole-frame texture.
        crop = ImageOps.expand(crop, border=max(12, round(0.12 * max(crop.size))), fill=255)
        decoded = []
        for view in (crop, ImageEnhance.Contrast(crop).enhance(1.8)):
            decoded = _decode_zxing(view)
            if decoded:
                break
        if not decoded:
            try:
                import zxingcpp
                for binarizer in (zxingcpp.Binarizer.GlobalHistogram, zxingcpp.Binarizer.FixedThreshold):
                    decoded = _decode_zxing(crop, binarizer=binarizer)
                    if decoded:
                        break
            except ImportError:
                pass
        for item in decoded:
            item["bbox_xyxy"] = _region_box(polygon)
        barcodes.extend(decoded)
        if barcodes:
            break
    if not barcodes:
        barcodes = _enlarged_barcodes(image)
    for item in barcodes:
        item["bbox_xyxy"] = _expand_scan_strip(item["bbox_xyxy"], image.width, image.height)
    return {"frame_quality": _frame_quality(image), "barcodes": barcodes,
            "barcode_regions": [{"bbox_xyxy": _region_box(p)} for p in polygons] if not barcodes else []}


# A crop this large already gives a barcode about 200 px, enough to read as is.
DISTANT_CROP_MAX_SIDE = 2000
SMALL_CROP_MAX_SIDE = 1000


def _enlarged_barcodes(image: Any) -> list[dict[str, Any]]:
    """Retry a distant item whose bars are too thin to read or locate.

    Bars about one pixel wide blur together; enlarging the whole crop gives
    ZXing enough pixels per bar. Boxes are mapped back to the crop's pixels.
    Crops of 1000-2000 px (a small barcode on a large still) get 2x only, to
    bound the cost; see docs/experiments/barcode-reader-gate-2026-11-14.md.
    """
    from PIL import Image
    side = max(image.size)
    if side >= DISTANT_CROP_MAX_SIDE:
        return []
    gray = image.convert("L")
    for scale in (2, 3) if side < SMALL_CROP_MAX_SIDE else (2,):
        view = gray.resize((image.width * scale, image.height * scale), Image.Resampling.BICUBIC)
        decoded = _decode_zxing(view)
        if not decoded:
            try:
                import zxingcpp
                decoded = _decode_zxing(view, binarizer=zxingcpp.Binarizer.FixedThreshold)
            except ImportError:
                return []
        if decoded:
            for item in decoded:
                item["bbox_xyxy"] = [value / scale for value in item["bbox_xyxy"]]
            return decoded
    return []


def _frame_quality(image: Any) -> dict[str, Any]:
    """Cheap capture hints, not a diagnosis of motion or glare."""
    import cv2
    import numpy as np

    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())
    reasons = []
    if blur_score < 20:
        reasons.append("blurred")
    if brightness < 25:
        reasons.append("too_dark")
    elif brightness > 235:
        reasons.append("too_bright")
    return {"usable": not reasons, "blur_score": round(blur_score, 1),
            "brightness": round(brightness, 1), "reasons": reasons}


def _analyse_frame(image: Any, *, fast: bool = False, boxes_only: bool = False) -> dict[str, Any]:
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

    if boxes_only:
        # Native per-item endpoints handle codes/marks. Frequent box updates need
        # neither barcode decoding nor localization; recovery frames retain both.
        return {"frame_quality": {"usable": not reasons, "blur_score": round(blur_score, 1),
                                 "brightness": round(brightness, 1), "reasons": reasons},
                "barcodes": [], "barcode_regions": []}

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
        "barcode_regions": [{"bbox_xyxy": _region_box(p), "corners_xy": p.tolist()}
                            for p in _barcode_regions(image)]
        if not barcodes else [],
    }


def make_handler(
    detector: Detector, *, max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
    product_catalog: dict[str, dict[str, Any]] | None = None,
    mark_preview: MarkPreview | None = None,
    condition_preview=None,
    closeup_type=None,
    bulk_detector: Detector | None = None,
) -> type[BaseHTTPRequestHandler]:
    product_catalog = product_catalog or {}
    web = files("bcrs_vision").joinpath("detector_web")
    assets = {
        "/": ("index.html", "text/html; charset=utf-8"),
        "/detector.css": ("detector.css", "text/css; charset=utf-8"),
        "/detector.js": ("detector.js", "text/javascript; charset=utf-8"),
        "/container-tracks.js": ("container-tracks.js", "text/javascript; charset=utf-8"),
        "/verdict.js": ("verdict.js", "text/javascript; charset=utf-8"),
                "/inspection-report.js": ("inspection-report.js", "text/javascript; charset=utf-8"),
        "/live-boxes.js": ("live-boxes.js", "text/javascript; charset=utf-8"),
        "/closeup-rolling.js": ("closeup-rolling.js", "text/javascript; charset=utf-8"),
        "/figtree.woff2": ("figtree.woff2", "font/woff2"),
        "/theme.js": ("theme.js", "text/javascript; charset=utf-8"),
    }

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            route = unquote(self.path.split("?", 1)[0])
            if route == "/api/health":
                self._send_json(
                    HTTPStatus.OK,
                    {"status": "ready", "model": detector.model_name,
                     "catalog_products": len(product_catalog),
                     "experimental_mark_available": mark_preview is not None,
                     "experimental_condition_available": condition_preview is not None,
                     "experimental_condition_classes": getattr(condition_preview, "supported_classes",
                         [getattr(condition_preview, "container_class", "plastic_bottle")] if condition_preview is not None else []),
                     "experimental_closeup_available": closeup_type is not None},
                )
                return
            if route in assets:
                name, mime = assets[route]
                self._send(HTTPStatus.OK, web.joinpath(name).read_bytes(), mime)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            route = unquote(self.path.split("?", 1)[0])
            if route not in {"/api/detect", "/api/mark-preview", "/api/barcode", "/api/condition",
                             "/api/closeup-type"}:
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
                options = parse_qs(self.path.partition("?")[2])
                fast = options.get("mode") == ["live"] and options.get("recover") != ["1"]
                test_mark = options.get("mark_test") == ["1"]
                if (test_mark or route == "/api/mark-preview") and mark_preview is None:
                    raise ValueError("Experimental mark model is not loaded")
                image_bytes = self.rfile.read(length)
                if route == "/api/closeup-type":
                    if closeup_type is None:
                        raise ValueError("Close-up type model is not loaded")
                    self._send_json(HTTPStatus.OK, closeup_type.predict(image_bytes))
                    return
                if route == "/api/condition":
                    if condition_preview is None:
                        raise ValueError("Experimental condition model is not loaded")
                    regions = json.loads(options.get("regions", ["[]"])[0])
                    classes = json.loads(options.get("classes", ["[]"])[0])
                    if not isinstance(regions, list) or not isinstance(classes, list):
                        raise ValueError("Condition regions and classes must be lists")
                    self._send_json(HTTPStatus.OK, condition_preview.predict(image_bytes, regions, classes))
                    return
                if route == "/api/barcode":
                    from PIL import Image, UnidentifiedImageError
                    try:
                        with Image.open(io.BytesIO(image_bytes)) as source:
                            source.load()
                            image = source.convert("RGB")
                    except (UnidentifiedImageError, OSError, ValueError) as exc:
                        raise ValueError("The uploaded file is not a readable image") from exc
                    if image.width < 16 or image.height < 16 or image.width * image.height > 50_000_000:
                        raise ValueError("Image dimensions are outside the supported range")
                    region = None
                    if "region" in options:
                        values = [float(value) for value in options["region"][0].split(",")]
                        if (len(values) != 4 or not all(0 <= value <= 1 for value in values)
                                or values[2] <= values[0] or values[3] <= values[1]):
                            raise ValueError("Barcode region must be four ordered coordinates from 0 to 1")
                        region = [value * (image.width if index % 2 == 0 else image.height)
                                  for index, value in enumerate(values)]
                    result = {"width": image.width, "height": image.height,
                              **_barcode_detail(image, region)}
                    result["product_matches"] = match_barcodes(result["barcodes"], product_catalog)
                    self._send_json(HTTPStatus.OK, result)
                    return
                if route == "/api/mark-preview":
                    self._send_json(HTTPStatus.OK, mark_preview.predict(image_bytes))
                    return
                bulk = options.get("batch") == ["1"]
                focus = None
                search = None
                if bulk and fast and "search" in options:
                    search = int(options["search"][0])
                    if not 0 <= search < 256:
                        raise ValueError("Search view must be an integer from 0 to 255")
                if bulk and fast and "focus" in options:
                    focus = json.loads(options["focus"][0])
                    if (not isinstance(focus, list) or len(focus) != 4 or
                        any(isinstance(v, bool) or not isinstance(v, (float,int)) or
                            not math.isfinite(v) or not 0 <= v <= 1 for v in focus) or
                        focus[2] <= focus[0] or focus[3] <= focus[1]):
                        raise ValueError("Focus must be four ordered coordinates from 0 to 1")
                if search is not None and focus is not None:
                    raise ValueError("Choose either a focus crop or a search view")
                # Bulk stills may use their own detector; live frames keep one model so tracks stay consistent.
                still_detector = bulk_detector if bulk_detector is not None and options.get("mode") != ["live"] else detector
                result = (still_detector.predict(image_bytes, fast=fast, bulk=True,
                          **({"focus": focus} if focus else {}), **({"search": search} if search is not None else {})) if bulk
                          else detector.predict(image_bytes, fast=fast))
                if test_mark:
                    try:
                        result["mark_candidates"] = mark_preview.predict(image_bytes)["marks"]
                    except Exception:
                        result["mark_candidates"] = []
                        result["mark_error"] = "Experimental mark inference failed"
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
    parser.add_argument("--weights", type=Path,
                        help="Bottle/can detector; default: the container model in configs/runtime-models.json")
    parser.add_argument("--bulk-weights", type=Path,
                        help="Detector for bulk still scans, run without discovery views; "
                        "default: the container_bulk model in configs/runtime-models.json")
    parser.add_argument("--box-type", type=Path,
                        help="Per-box can/bottle check for single-item mode (runs in PyTorch); "
                        "default: the box_type model in configs/runtime-models.json")
    parser.add_argument("--device", default="0", help="GPU index such as 0, mps on Apple Silicon, or cpu")
    parser.add_argument("--confidence", type=float, default=0.10)
    parser.add_argument("--bulk-imgsz", type=int, choices=BULK_IMGSZ_CHOICES, default=DEFAULT_BULK_IMGSZ,
                        help="Full-frame bulk detection resolution; larger inputs may improve small-object recall at a latency cost")
    parser.add_argument("--diagnostics", action="store_true",
                        help="Include per-stage candidate boxes and counts in detection responses and scan exports")
    parser.add_argument("--display-confidence", type=float, default=0.30,
                        help="Minimum displayed single-container score; batch count uses at least 0.30")
    parser.add_argument("--host", default="127.0.0.1",
                        help="Interface to listen on; use 0.0.0.0 only inside a hosted container")
    parser.add_argument("--port", type=int, default=8768)
    parser.add_argument("--product-catalog", type=Path, help="Optional photo-checked product-volume JSON catalog")
    parser.add_argument("--mark-weights", type=Path, help="BCRS mark detector; never establishes refund eligibility. "
                        "Default: the bcrs_mark model in configs/runtime-models.json")
    parser.add_argument("--condition-weights", type=Path, help="Experimental shape classifier: a bottle checkpoint or a "
                        "merged bottle+can checkpoint. Default: runs/condition/shape-shared-v2/best.pt if present, "
                        "else the bottle_shape_experimental model in configs/runtime-models.json")
    parser.add_argument("--closeup-weights", type=Path, help="Experimental bottle/can classifier for containers held close to the camera")
    parser.add_argument("--can-condition-weights", type=Path,
                        help="Can-shape checkpoint; auto-loads the local PSU pilot if present")
    parser.add_argument("--onnx", action="store_true",
                        help="Run the container, mark and shape models from the best.onnx files written by "
                        "scripts/export_onnx.py in ONNX Runtime (CPU only)")
    parser.add_argument("--threads", type=int,
                        help="CPU inference threads; default: the container's CPU quota when limited, else library defaults")
    args = parser.parse_args(argv)
    weights = args.weights or manifest_weights("container")
    bulk_weights = args.bulk_weights or manifest_weights("container_bulk")
    args.box_type = args.box_type or manifest_weights("box_type")
    args.mark_weights = args.mark_weights or manifest_weights("bcrs_mark")
    # Prefer the merged bottle+can model (scripts/merge_condition_models.py) when
    # present and no shape weights were named; otherwise the separate pair.
    local_shared_weights = REPO_ROOT / "runs/condition/shape-shared-v2/best.pt"
    use_shared = not args.condition_weights and not args.can_condition_weights and local_shared_weights.is_file()
    args.condition_weights = args.condition_weights or (
        local_shared_weights if use_shared else manifest_weights("bottle_shape_experimental"))
    local_can_weights = REPO_ROOT / "runs/condition/psu-can-local-v2/best.pt"
    args.can_condition_weights = args.can_condition_weights or (
        local_can_weights if not use_shared and local_can_weights.is_file() else None)
    from bcrs_vision.onnx_runtime import cpu_quota, limit_yolo_threads, onnx_weights
    threads = args.threads or cpu_quota()
    if threads:
        import torch
        torch.set_num_threads(threads)
    if args.onnx:
        if args.device != "cpu":
            parser.error("--onnx runs on the CPU; pass --device cpu")
        weights, args.mark_weights = onnx_weights(weights), onnx_weights(args.mark_weights)
        bulk_weights = onnx_weights(bulk_weights)
    print(f"Container model: {weights}\nBulk still model: {bulk_weights}\nBox check: {args.box_type}\n"
          f"Mark model: {args.mark_weights}\n"
          f"Shape model: {args.condition_weights}{' (onnx)' if args.onnx else ''}\n"
          f"Can shape model: {args.can_condition_weights or ('in the shared shape model' if use_shared else 'not loaded')}{' (onnx)' if args.onnx and args.can_condition_weights else ''}\n"
          f"CPU threads: {threads or 'library default'}", flush=True)
    detector = UltralyticsDetector(
        weights,
        device=args.device,
        confidence=args.confidence,
        display_confidence=args.display_confidence,
        bulk_imgsz=args.bulk_imgsz,
        diagnostics=args.diagnostics,
        box_type=args.box_type,
    )
    # The check is left off here: in piles it turns bottles into cans (balanced-retrain-2026-11-06.md).
    bulk_detector = UltralyticsDetector(
        bulk_weights,
        device=args.device,
        confidence=args.confidence,
        display_confidence=args.display_confidence,
        bulk_imgsz=args.bulk_imgsz,
        diagnostics=args.diagnostics,
        still_views=False,
    )
    # min_input_size: a far container's small crop is not upscaled to 1280, which blurs
    # the mark (docs/experiments/mark-distance-2026-11-14.md).
    preview = MarkPreview(args.mark_weights, input_size=1280, rotated_fallback=True,
                          split_fallback=True, device=args.device,
                          min_input_size=320) if args.mark_weights else None
    if preview is not None and args.device == "mps":
        # Concurrent first-use execution of separate YOLO models crashed the
        # local Metal backend. Share the execution lock on this device; CPU
        # image analysis and independent barcode requests remain parallel.
        preview.lock = detector._lock
    if args.onnx and threads:
        limit_yolo_threads(detector._model, weights, threads)
        limit_yolo_threads(bulk_detector._model, bulk_weights, threads)
        if preview is not None:
            limit_yolo_threads(preview.model, args.mark_weights, threads)
    from bcrs_vision.condition_preview import ConditionPreview, ConditionModels
    shape_models = [ConditionPreview(args.condition_weights, onnx=args.onnx,
                                    threads=threads)] if args.condition_weights else []
    if args.can_condition_weights:
        shape_models.append(ConditionPreview(args.can_condition_weights, onnx=args.onnx,
                                             threads=threads, container_class="metal_can"))
    condition = ConditionModels(*shape_models) if shape_models else None
    from bcrs_vision.closeup_type import CloseupType
    closeup = CloseupType(args.closeup_weights) if args.closeup_weights else None
    handler = make_handler(detector, product_catalog=load_product_catalog(args.product_catalog),
                           mark_preview=preview, condition_preview=condition, closeup_type=closeup,
                           bulk_detector=bulk_detector)
    with ThreadingHTTPServer((args.host, args.port), handler) as server:
        print(f"Detector app: http://{args.host}:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
