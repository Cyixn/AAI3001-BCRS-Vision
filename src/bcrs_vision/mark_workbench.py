"""Local review of BCRS Deposit Mark boxes on grouped photographs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import threading
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import unquote


def prepare_queue(intake: Path, originals: Path, data_root: Path, queue: Path) -> list[dict[str, Any]]:
    """Seed a new queue with oriented, metadata-free images; never overwrite reviews."""
    from PIL import Image, ImageOps

    if queue.exists():
        raise FileExistsError(f"review queue already exists: {queue}")
    with intake.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("empty intake")
    names = [row["filename"] for row in rows]
    if len(names) != len(set(names)):
        raise ValueError("duplicate filenames in intake")
    if any(not row["physical_container_id"] for row in rows):
        raise ValueError("all photos need confirmed physical-container IDs")

    relative_dir = Path("interim/bcrs-mark-review-images")
    output_dir = data_root / relative_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for index, row in enumerate(rows, 1):
        source = originals / row["filename"]
        if not source.is_file():
            raise FileNotFoundError(source)
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        target = output_dir / f"{source.stem}.jpg"
        if target.exists():
            raise FileExistsError(f"normalized image already exists: {target}")
        with Image.open(source) as opened:
            oriented = ImageOps.exif_transpose(opened).convert("RGB")
            width, height = oriented.size
            oriented.save(target, "JPEG", quality=95, exif=b"")
        related = [part for part in row.get("related_physical_container_ids", "").split("|") if part]
        if not related:
            related = [row["physical_container_id"]]
        if row["physical_container_id"] not in related:
            raise ValueError(f"primary physical container absent from related IDs: {source.name}")
        records.append({
            "image_id": f"DM-REVIEW-{index:03d}",
            "filename": row["filename"],
            "image_path": (relative_dir / target.name).as_posix(),
            "source_drive_id": row["drive_file_id"],
            "source_sha256": digest,
            "physical_container_id": row["physical_container_id"],
            "physical_container_ids": related,
            "split_group_id": row.get("split_group_id") or row["physical_container_id"],
            "session_id": row.get("session_id", ""),
            "width": width,
            "height": height,
            "status": "pending",
            "boxes_xyxy": [],
            "notes": "",
        })
    queue.parent.mkdir(parents=True, exist_ok=True)
    queue.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    return records


def read_queue(queue: Path) -> list[dict[str, Any]]:
    records = [json.loads(line) for line in queue.read_text(encoding="utf-8").splitlines() if line]
    if not records or len({row["image_id"] for row in records}) != len(records):
        raise ValueError("queue is empty or contains duplicate image IDs")
    return records


def validate_edit(record: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    status = payload.get("status")
    if status not in {"positive", "negative", "skip"}:
        raise ValueError("status must be positive, negative, or skip")
    boxes = payload.get("boxes_xyxy")
    if not isinstance(boxes, list):
        raise ValueError("boxes must be a list")
    if status == "positive" and not boxes:
        raise ValueError("draw at least one Deposit Mark box")
    if status != "positive" and boxes:
        raise ValueError("negative and skipped photos cannot have mark boxes")
    for box in boxes:
        if not isinstance(box, list) or len(box) != 4 or any(type(v) not in {int, float} for v in box):
            raise ValueError("each box needs four numeric coordinates")
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= record["width"] and 0 <= y1 < y2 <= record["height"]):
            raise ValueError("mark box must be inside the image")
    notes = payload.get("notes", "")
    if not isinstance(notes, str) or len(notes) > 1000:
        raise ValueError("notes must be text of at most 1000 characters")
    return {**record, "status": status, "review_status": "reviewed",
            "reviewed_at": datetime.now(timezone.utc).isoformat(),
            "boxes_xyxy": [[round(float(v), 1) for v in box] for box in boxes],
            "notes": notes.strip()}


def make_handler(queue: Path, data_root: Path) -> type[BaseHTTPRequestHandler]:
    records = read_queue(queue)
    by_id = {row["image_id"]: row for row in records}
    root = data_root.resolve()
    for row in records:
        image = (root / row["image_path"]).resolve()
        if not image.is_relative_to(root) or not image.is_file():
            raise FileNotFoundError(row["image_path"])
    web = files("bcrs_vision").joinpath("mark_review_web")
    lock = threading.Lock()
    assets = {"/": ("index.html", "text/html; charset=utf-8"),
              "/app.js": ("app.js", "text/javascript; charset=utf-8"),
              "/style.css": ("style.css", "text/css; charset=utf-8")}

    class Handler(BaseHTTPRequestHandler):
        def send_data(self, status: HTTPStatus, data: bytes, mime: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            route = unquote(self.path.split("?", 1)[0])
            if route == "/api/records":
                self.send_data(HTTPStatus.OK, json.dumps({"records": records}).encode(), "application/json")
            elif route in assets:
                name, mime = assets[route]
                self.send_data(HTTPStatus.OK, web.joinpath(name).read_bytes(), mime)
            elif route.startswith("/images/"):
                row = by_id.get(route.removeprefix("/images/"))
                if row is None:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                self.send_data(HTTPStatus.OK, (root / row["image_path"]).read_bytes(), "image/jpeg")
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if self.path != "/api/review":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 65536:
                    raise ValueError("invalid request size")
                payload = json.loads(self.rfile.read(size))
                if not isinstance(payload, dict) or not isinstance(payload.get("image_id"), str):
                    raise ValueError("invalid review request")
                with lock:
                    old = by_id.get(payload["image_id"])
                    if old is None:
                        self.send_error(HTTPStatus.NOT_FOUND)
                        return
                    edited = validate_edit(old, payload)
                    index = records.index(old)
                    updated = records.copy()
                    updated[index] = edited
                    temporary = queue.with_suffix(queue.suffix + ".tmp")
                    temporary.write_text("".join(json.dumps(row) + "\n" for row in updated), encoding="utf-8")
                    temporary.replace(queue)
                    records[index] = edited
                    by_id[edited["image_id"]] = edited
                self.send_data(HTTPStatus.OK, json.dumps(edited).encode(), "application/json")
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                self.send_error(HTTPStatus.BAD_REQUEST, str(exc))

    return Handler


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queue", type=Path)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--intake", type=Path)
    parser.add_argument("--originals", type=Path)
    parser.add_argument("--port", type=int, default=8769)
    args = parser.parse_args(argv)
    if args.intake or args.originals:
        if not args.intake or not args.originals:
            parser.error("--intake and --originals must be provided together")
        prepare_queue(args.intake, args.originals, args.data_root, args.queue)
    handler = make_handler(args.queue, args.data_root)
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"Deposit Mark review: http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
