"""Local editor for a staged, unreviewed batch of team photographs."""

from __future__ import annotations

import argparse
import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import unquote

from bcrs_vision.data.manifest import read_manifest, write_manifest
from bcrs_vision.demo import resolved_image_path

CLASSES = {"plastic_bottle", "metal_can"}
ATTRIBUTES = {
    "deposit_mark_visibility": {"visible", "not_detected", "unclear"},
    "barcode_visibility": {"clear", "degraded", "not_detected", "unclear"},
    "label_condition": {"intact", "damaged", "missing", "not_visible", "unclear"},
    "deformation": {"intact", "light", "severe", "unclear"},
    "liquid_evidence": {"none_visible", "visible", "cannot_determine"},
    "occlusion": {"none", "partial", "heavy"},
    "truncated": {True, False},
}


def seed_batch(
    image_dir: Path, output: Path, pilot_manifest: Path, *, collector: str = "C04",
    weights: Path | None = None,
) -> list[dict[str, Any]]:
    """Create an annotation queue. Suggestions are never marked reviewed."""
    from PIL import Image

    if output.exists():
        raise FileExistsError(f"Batch already exists; refusing to overwrite reviews: {output}")
    images = sorted(path for path in image_dir.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not images:
        raise ValueError(f"No images in {image_dir}")
    pilot = {
        Path(record["image_path"]).name.lower(): record
        for record in read_manifest(pilot_manifest)
        if record.get("collector_id") == collector
    }
    group_classes: dict[str, str] = {}
    group_ids: dict[str, str] = {}
    for filename, record in pilot.items():
        group = filename.split(" ", 1)[0].lower()
        if record["objects"]:
            group_classes[group] = record["objects"][0]["class_name"]
            group_ids[group] = record["objects"][0]["container_id"]

    predictions: dict[str, tuple[list[float], float]] = {}
    if weights is not None:
        from ultralytics import YOLO

        model = YOLO(str(weights))
        for image, result in zip(images, model.predict([str(path) for path in images], conf=0.15, verbose=False)):
            if len(result.boxes):
                box = max(result.boxes, key=lambda item: float(item.conf.item()))
                predictions[image.name] = (
                    [round(float(value), 1) for value in box.xyxy[0].tolist()],
                    round(float(box.conf.item()), 3),
                )

    records: list[dict[str, Any]] = []
    for index, image in enumerate(images, 1):
        with Image.open(image) as opened:
            width, height = opened.size
        old = pilot.get(image.name.lower())
        group = image.stem.split(" ", 1)[0]
        if old and (old["width"], old["height"]) != (width, height):
            raise ValueError(f"Pilot dimensions differ for {image.name}; do not copy its box")
        suggestion = predictions.get(image.name)
        records.append({
            "image_id": f"{collector}-NEXT-{index:03d}",
            "image_path": f"interim/{image_dir.name}/{image.name}",
            "filename": image.name,
            "group": group,
            "collector_id": collector,
            "width": width,
            "height": height,
            "status": "pilot_reviewed" if old else "pending",
            "class_name": old["objects"][0]["class_name"] if old else group_classes.get(group.lower()),
            "bbox_xyxy": old["objects"][0]["bbox_xyxy"] if old else suggestion[0] if suggestion else None,
            "box_origin": "pilot_reviewed" if old else "model_suggestion" if suggestion else "none",
            "suggestion_confidence": suggestion[1] if suggestion and not old else None,
            "attributes": old["objects"][0]["attributes"] if old else {},
            "pilot_image_id": old["image_id"] if old else None,
            "container_id": old["objects"][0]["container_id"] if old else group_ids.get(group.lower()),
            "session_id": old["session_id"] if old else None,
            "notes": "",
        })
    output.parent.mkdir(parents=True, exist_ok=True)
    write_manifest(records, output)
    return records


def validate_edit(record: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    if record["status"] == "pilot_reviewed":
        raise ValueError("Pilot-review records are read-only")
    status = payload.get("status")
    if status not in {"checked", "skip"}:
        raise ValueError("status must be checked or skip")
    notes = payload.get("notes", "")
    if not isinstance(notes, str) or len(notes) > 1000:
        raise ValueError("notes must be text of at most 1000 characters")
    edited = dict(record)
    edited["status"] = status
    edited["notes"] = notes.strip()
    if status == "skip":
        edited["class_name"] = None
        edited["bbox_xyxy"] = None
        edited["attributes"] = {}
        return edited
    name = payload.get("class_name")
    box = payload.get("bbox_xyxy")
    if name not in CLASSES:
        raise ValueError("choose bottle or can")
    if not isinstance(box, list) or len(box) != 4 or any(type(value) not in {int, float} for value in box):
        raise ValueError("draw a container box")
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= record["width"] and 0 <= y1 < y2 <= record["height"]):
        raise ValueError("box must be inside the image")
    attrs = payload.get("attributes", {})
    if not isinstance(attrs, dict) or any(key not in ATTRIBUTES or value not in ATTRIBUTES[key] for key, value in attrs.items()):
        raise ValueError("invalid visible-evidence label")
    edited.update(class_name=name, bbox_xyxy=[round(float(value), 1) for value in box],
                  attributes=attrs, box_origin="human_checked", suggestion_confidence=None)
    return edited


def make_handler(queue_path: Path, images_root: Path) -> type[BaseHTTPRequestHandler]:
    records = read_manifest(queue_path)
    if len({record["image_id"] for record in records}) != len(records):
        raise ValueError("duplicate image IDs in batch")
    by_id = {record["image_id"]: record for record in records}
    root = images_root.resolve()
    for record in records:
        if not resolved_image_path(root, record["image_path"]).is_file():
            raise FileNotFoundError(record["image_path"])
    lock = threading.Lock()
    web = files("bcrs_vision").joinpath("annotation_web")
    assets = {"/": ("index.html", "text/html; charset=utf-8"),
              "/style.css": ("style.css", "text/css; charset=utf-8"),
              "/app.js": ("app.js", "text/javascript; charset=utf-8")}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            route = unquote(self.path.split("?", 1)[0])
            if route == "/api/records":
                self.send_data(HTTPStatus.OK, json.dumps({"records": records}).encode(), "application/json")
            elif route in assets:
                filename, mime = assets[route]
                self.send_data(HTTPStatus.OK, web.joinpath(filename).read_bytes(), mime)
            elif route.startswith("/images/"):
                record = by_id.get(route.removeprefix("/images/"))
                if not record:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                image = resolved_image_path(root, record["image_path"])
                mime = "image/png" if image.suffix.lower() == ".png" else "image/jpeg"
                self.send_data(HTTPStatus.OK, image.read_bytes(), mime)
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if self.path != "/api/annotation":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 65536:
                    raise ValueError("invalid request size")
                payload = json.loads(self.rfile.read(size))
                if not isinstance(payload, dict) or not isinstance(payload.get("image_id"), str):
                    raise ValueError("invalid annotation request")
                with lock:
                    old = by_id.get(payload["image_id"])
                    if old is None:
                        self.send_error(HTTPStatus.NOT_FOUND)
                        return
                    edited = validate_edit(old, payload)
                    index = records.index(old)
                    updated = records.copy()
                    updated[index] = edited
                    temporary = queue_path.with_suffix(queue_path.suffix + ".tmp")
                    write_manifest(updated, temporary)
                    temporary.replace(queue_path)
                    records[index] = edited
                    by_id[edited["image_id"]] = edited
                self.send_data(HTTPStatus.OK, json.dumps(edited).encode(), "application/json")
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                self.send_error(HTTPStatus.BAD_REQUEST, str(exc))

        def send_data(self, status: HTTPStatus, data: bytes, mime: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

    return Handler


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Local photo annotation workbench")
    parser.add_argument("queue", type=Path)
    parser.add_argument("--images-root", type=Path, default=Path("data"))
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--seed-folder", type=Path)
    parser.add_argument("--pilot-manifest", type=Path, default=Path("data/annotations/pilot50-reconciled-reviewed.jsonl"))
    parser.add_argument("--collector", default="C04")
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args(argv)
    if args.seed_folder:
        records = seed_batch(args.seed_folder, args.queue, args.pilot_manifest,
                             collector=args.collector, weights=args.weights)
        print(f"Staged {len(records)} photos; {sum(r['status'] == 'pending' for r in records)} need review")
    handler = make_handler(args.queue, args.images_root)
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"Annotation workbench: http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
