"""Local, read-only preview of annotated images and rule assessments."""

from __future__ import annotations

import argparse
import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path, PurePosixPath
from typing import Any, Sequence
from urllib.parse import unquote

from bcrs_vision.assessment.rules import assess_visible_evidence
from bcrs_vision.data.manifest import read_manifest, write_manifest
from bcrs_vision.data.validation import validate_manifest


def resolved_image_path(images_root: Path, image_path: str) -> Path:
    """Resolve a manifest image path without allowing traversal outside the root."""
    relative = PurePosixPath(image_path.replace("\\", "/"))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"unsafe image path: {image_path}")
    root = images_root.resolve()
    target = root.joinpath(*relative.parts).resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"image path leaves root: {image_path}")
    return target


def preview_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Add rule results to human annotations; never describe them as predictions."""
    result: list[dict[str, Any]] = []
    for record in records:
        objects = []
        for obj in record["objects"]:
            assessment = assess_visible_evidence(obj["class_name"], obj["attributes"])
            objects.append(
                {
                    "annotation_id": obj["annotation_id"],
                    "container_id": obj["container_id"],
                    "class_name": obj["class_name"],
                    "bbox_xyxy": obj["bbox_xyxy"],
                    "attributes": obj["attributes"],
                    "assessment": assessment.as_dict(),
                }
            )
        result.append(
            {
                "image_id": record["image_id"],
                "width": record["width"],
                "height": record["height"],
                "source_type": record["source_type"],
                "review_status": record.get("review_status", "review_status_unknown"),
                "review": record.get("review", {}),
                "image_url": f"/images/{record['image_id']}",
                "objects": objects,
            }
        )
    return result


def apply_review(
    records: list[dict[str, Any]], image_id: str, decision: str, notes: str = ""
) -> dict[str, Any]:
    """Apply a simple second-pass decision to one record."""
    if decision not in {"approve", "flag"}:
        raise ValueError("decision must be approve or flag")
    if len(notes) > 1000:
        raise ValueError("notes must be 1000 characters or fewer")
    record = next((item for item in records if item.get("image_id") == image_id), None)
    if record is None:
        raise KeyError(image_id)
    record["review_status"] = "reviewed" if decision == "approve" else "needs_correction"
    record["review"] = {"decision": decision, "notes": notes.strip()}
    return record


def make_handler(
    manifest_path: Path, images_root: Path, *, editable: bool = False
) -> type[BaseHTTPRequestHandler]:
    records = read_manifest(manifest_path)
    issues = validate_manifest(records, images_root=images_root)
    if issues:
        raise ValueError("invalid manifest: " + "; ".join(issue.format() for issue in issues))
    by_id = {record["image_id"]: record for record in records}
    lock = threading.Lock()

    def payload() -> bytes:
        return json.dumps({
            "mode": "human_annotation_preview",
            "warning": "Boxes and attributes are human first-pass annotations, not model predictions.",
            "editable": editable,
            "records": preview_records(records),
        }).encode("utf-8")
    web = files("bcrs_vision").joinpath("web")
    assets = {
        "/": ("index.html", "text/html; charset=utf-8"),
        "/style.css": ("style.css", "text/css; charset=utf-8"),
        "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    }

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            route = unquote(self.path.split("?", 1)[0])
            if route == "/api/records":
                self._send(HTTPStatus.OK, payload(), "application/json; charset=utf-8")
                return
            if route in assets:
                name, mime = assets[route]
                self._send(HTTPStatus.OK, web.joinpath(name).read_bytes(), mime)
                return
            if route.startswith("/images/"):
                image_id = route.removeprefix("/images/")
                record = by_id.get(image_id)
                if record is None:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                try:
                    image = resolved_image_path(images_root, record["image_path"])
                    data = image.read_bytes()
                except (ValueError, OSError):
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                mime = "image/png" if image.suffix.lower() == ".png" else "image/jpeg"
                self._send(HTTPStatus.OK, data, mime)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            route = unquote(self.path.split("?", 1)[0])
            if route != "/api/review" or not editable:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 65536:
                    raise ValueError("invalid request size")
                body = json.loads(self.rfile.read(length))
                image_id = body.get("image_id")
                decision = body.get("decision")
                notes = body.get("notes", "")
                if not isinstance(image_id, str) or not isinstance(decision, str) or not isinstance(notes, str):
                    raise ValueError("invalid review fields")
                with lock:
                    record = apply_review(records, image_id, decision, notes)
                    temporary = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
                    write_manifest(records, temporary)
                    temporary.replace(manifest_path)
                response = json.dumps(preview_records([record])[0]).encode("utf-8")
                self._send(HTTPStatus.OK, response, "application/json; charset=utf-8")
            except KeyError:
                self.send_error(HTTPStatus.NOT_FOUND)
            except (ValueError, json.JSONDecodeError) as exc:
                self.send_error(HTTPStatus.BAD_REQUEST, str(exc))

        def _send(self, status: HTTPStatus, data: bytes, mime: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

    return Handler


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Preview annotated BCRS images locally")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--images-root", type=Path, default=Path("data"))
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--editable",
        action="store_true",
        help="allow approve/flag review decisions to be saved to the manifest",
    )
    args = parser.parse_args(argv)
    handler = make_handler(args.manifest, args.images_root, editable=args.editable)
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"Human-annotation preview: http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
