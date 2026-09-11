from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable


class ManifestError(ValueError):
    """Raised when a manifest cannot be parsed."""


def read_manifest(path: str | Path) -> list[dict[str, Any]]:
    manifest_path = Path(path)
    records: list[dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ManifestError(
                    f"{manifest_path}:{line_number}: invalid JSON: {exc.msg}"
                ) from exc
            if not isinstance(record, dict):
                raise ManifestError(
                    f"{manifest_path}:{line_number}: each line must contain an object"
                )
            record["_manifest_line"] = line_number
            records.append(record)
    return records


def write_manifest(records: Iterable[dict[str, Any]], path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for source_record in records:
            record = {key: value for key, value in source_record.items() if key != "_manifest_line"}
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True))
            handle.write("\n")

