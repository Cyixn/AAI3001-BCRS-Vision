"""Local editor for correcting multi-item draft boxes into a reviewed YOLO dataset.

Reads a draft YOLO dataset (draft_multi_item_labels.py output) and never changes it. Each saved
photo is written to the reviewed folder: its image, its YOLO label file and its status. Skipped
photos are removed from the reviewed dataset. Test photos come first in the queue.

  python -m bcrs_vision.multi_box_workbench data/annotations/multi-item-2026-11-05-draft \
      data/annotations/multi-item-2026-11-05-reviewed
"""

from __future__ import annotations

import argparse
import json
import shutil
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import unquote

# "hand" is appended so existing two-class label files keep their indices.
CLASSES = ("plastic_bottle", "metal_can", "hand")
SPLITS = ("test", "train")
MAX_BOXES = 100


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _read_boxes(label: Path, width: int, height: int, guessed: set[int]) -> list[dict[str, Any]]:
    boxes = []
    for number, line in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        cls, cx, cy, bw, bh = line.split()
        cx, cy, bw, bh = float(cx) * width, float(cy) * height, float(bw) * width, float(bh) * height
        boxes.append({"class_name": CLASSES[int(cls)],
                      "bbox_xyxy": [round(v, 1) for v in (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)],
                      "guessed": number in guessed})
    return boxes


def _statuses(reviewed: Path) -> dict[str, dict[str, str]]:
    path = reviewed / "status.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def load_queue(draft: Path, reviewed: Path) -> list[dict[str, Any]]:
    """Every draft photo, showing its reviewed boxes once it has been saved."""
    from PIL import Image

    review = json.loads((draft / "review.json").read_text(encoding="utf-8"))["images"]
    statuses = _statuses(reviewed)
    records = []
    for split in SPLITS:
        for image in sorted((draft / "images" / split).glob("*.jpg")):
            key = f"{split}/{image.stem}"
            with Image.open(image) as opened:
                width, height = opened.size
            saved = statuses.get(key)
            if saved and saved["status"] == "checked":
                boxes = _read_boxes(reviewed / "labels" / split / f"{image.stem}.txt", width, height, set())
            elif saved:
                boxes = []
            else:
                guessed = set(review.get(key, {}).get("class_guessed_lines", []))
                boxes = _read_boxes(draft / "labels" / split / f"{image.stem}.txt", width, height, guessed)
            records.append({"id": key, "split": split, "name": image.stem, "image": str(image),
                            "width": width, "height": height, "boxes": boxes,
                            "status": saved["status"] if saved else "draft",
                            "note": saved.get("note", "") if saved else ""})
    return records


def validate_review(record: dict[str, Any], payload: dict[str, Any]) -> list[dict[str, Any]]:
    status = payload.get("status")
    if status not in {"checked", "skip"}:
        raise ValueError("status must be checked or skip")
    if status == "skip":
        return []
    boxes = payload.get("boxes")
    if not isinstance(boxes, list) or len(boxes) > MAX_BOXES:
        raise ValueError(f"boxes must be a list of at most {MAX_BOXES}")
    clean = []
    for box in boxes:
        if not isinstance(box, dict) or box.get("class_name") not in CLASSES:
            raise ValueError("every box needs bottle, can or hand")
        xyxy = box.get("bbox_xyxy")
        if not isinstance(xyxy, list) or len(xyxy) != 4 or any(type(v) not in {int, float} for v in xyxy):
            raise ValueError("every box needs four numbers")
        x1, y1, x2, y2 = xyxy
        if not (0 <= x1 < x2 <= record["width"] and 0 <= y1 < y2 <= record["height"]):
            raise ValueError("every box must lie inside the image")
        clean.append({"class_name": box["class_name"], "bbox_xyxy": [round(float(v), 1) for v in xyxy]})
    return clean


def save_review(reviewed: Path, record: dict[str, Any], boxes: list[dict[str, Any]], *,
                status: str, note: str) -> None:
    """Write one photo's review; a skipped photo is taken out of the reviewed dataset."""
    split, name = record["split"], record["name"]
    label = reviewed / "labels" / split / f"{name}.txt"
    image = reviewed / "images" / split / f"{name}.jpg"
    if status == "checked":
        width, height = record["width"], record["height"]
        lines = [f"{CLASSES.index(b['class_name'])} {(b['bbox_xyxy'][0] + b['bbox_xyxy'][2]) / 2 / width:.6f} "
                 f"{(b['bbox_xyxy'][1] + b['bbox_xyxy'][3]) / 2 / height:.6f} "
                 f"{(b['bbox_xyxy'][2] - b['bbox_xyxy'][0]) / width:.6f} "
                 f"{(b['bbox_xyxy'][3] - b['bbox_xyxy'][1]) / height:.6f}" for b in boxes]
        _atomic_write(label, "".join(line + "\n" for line in lines))
        if not image.is_file():
            image.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(record["image"], image)
    else:
        label.unlink(missing_ok=True)
        image.unlink(missing_ok=True)
    statuses = _statuses(reviewed)
    statuses[record["id"]] = {"status": status, "note": note}
    _atomic_write(reviewed / "status.json", json.dumps(statuses, indent=1, sort_keys=True))
    _atomic_write(reviewed / "classes.txt", "".join(c + "\n" for c in CLASSES))
    _atomic_write(reviewed / "dataset.yaml", f"path: {reviewed.resolve().as_posix()}\ntrain: images/train\n"
                  "val: images/test\ntest: images/test\nnames:\n"
                  + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)))


def make_handler(draft: Path, reviewed: Path) -> type[BaseHTTPRequestHandler]:
    records = load_queue(draft, reviewed)
    by_id = {record["id"]: record for record in records}
    lock = threading.Lock()
    web = files("bcrs_vision").joinpath("multi_box_web")
    assets = {"/": ("index.html", "text/html; charset=utf-8"),
              "/style.css": ("style.css", "text/css; charset=utf-8"),
              "/app.js": ("app.js", "text/javascript; charset=utf-8")}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            route = unquote(self.path.split("?", 1)[0])
            if route == "/api/records":
                public = [{k: v for k, v in r.items() if k != "image"} for r in records]
                self.send_data(HTTPStatus.OK, json.dumps({"records": public}).encode(), "application/json")
            elif route in assets:
                filename, mime = assets[route]
                self.send_data(HTTPStatus.OK, web.joinpath(filename).read_bytes(), mime)
            elif route.startswith("/images/") and route.removeprefix("/images/") in by_id:
                record = by_id[route.removeprefix("/images/")]
                self.send_data(HTTPStatus.OK, Path(record["image"]).read_bytes(), "image/jpeg")
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if self.path != "/api/review":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 262144:
                    raise ValueError("invalid request size")
                payload = json.loads(self.rfile.read(size))
                if not isinstance(payload, dict) or payload.get("id") not in by_id:
                    raise ValueError("unknown photo")
                note = payload.get("note", "")
                if not isinstance(note, str) or len(note) > 1000:
                    raise ValueError("note must be text of at most 1000 characters")
                with lock:
                    record = by_id[payload["id"]]
                    boxes = validate_review(record, payload)
                    save_review(reviewed, record, boxes, status=payload["status"], note=note.strip())
                    record.update(status=payload["status"], note=note.strip(),
                                  boxes=[{**b, "guessed": False} for b in boxes])
                self.send_data(HTTPStatus.OK, json.dumps({k: v for k, v in record.items() if k != "image"}).encode(),
                               "application/json")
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

        def log_message(self, *args) -> None:
            pass

    return Handler


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Correct multi-item draft boxes")
    parser.add_argument("draft", type=Path, help="draft YOLO dataset with review.json")
    parser.add_argument("reviewed", type=Path, help="where corrected labels are written")
    parser.add_argument("--port", type=int, default=8770)
    args = parser.parse_args(argv)
    handler = make_handler(args.draft, args.reviewed)
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"Multi-box workbench: http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
