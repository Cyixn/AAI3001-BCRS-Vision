"""Inventory unlabelled team photos without turning them into annotations."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
COLLECTOR = re.compile(r"C\d{2}$")
SESSION = re.compile(r"(?:C\d{2}-)?S\d{2}$")
CONTAINER = re.compile(r"C\d{2}-\d{3}$")
FIELDNAMES = (
    "image_path",
    "collector_id",
    "session_id",
    "container_id",
    "bytes",
    "sha256",
    "intake_status",
)


def inventory_images(raw_root: Path) -> list[dict[str, str | int]]:
    """Return a deterministic, read-only inventory of files below ``data/raw``.

    Expected layout: ``raw/C01/C01-S01/C01-001/original.jpg``. A missing
    container folder is flagged for review, not interpreted as a negative image.
    """
    if not raw_root.is_dir():
        raise ValueError(f"image root is not a directory: {raw_root}")

    rows: list[dict[str, str | int]] = []
    paths = sorted(
        (p for p in raw_root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda p: p.relative_to(raw_root).as_posix().casefold(),
    )
    hashes: dict[str, str] = {}
    for path in paths:
        parts = path.relative_to(raw_root).parts
        collector = parts[0] if len(parts) >= 2 and COLLECTOR.fullmatch(parts[0]) else ""
        session = parts[1] if len(parts) >= 3 and SESSION.fullmatch(parts[1]) else ""
        if session and session.startswith("C") and not session.startswith(collector + "-"):
            session = ""
        container = parts[2] if len(parts) >= 4 and CONTAINER.fullmatch(parts[2]) else ""
        if container and not container.startswith(collector + "-"):
            container = ""
        if not collector or not session:
            status = "needs_structure_review"
        elif not container:
            status = "needs_container_id"
        else:
            status = "ready_for_annotation"

        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        hexdigest = digest.hexdigest()
        if hexdigest in hashes:
            status = "duplicate_bytes_review"
        else:
            hashes[hexdigest] = path.as_posix()

        rows.append(
            {
                "image_path": (Path(raw_root.name) / path.relative_to(raw_root)).as_posix(),
                "collector_id": collector,
                "session_id": session,
                "container_id": container,
                "bytes": path.stat().st_size,
                "sha256": hexdigest,
                "intake_status": status,
            }
        )
    return rows
