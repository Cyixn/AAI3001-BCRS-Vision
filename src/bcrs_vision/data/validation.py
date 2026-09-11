from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any


SCHEMA_VERSION = "1.0"
SOURCE_TYPES = {"team", "external"}
SPLITS = {None, "train", "val", "test"}
DETECTION_CLASSES = {"plastic_bottle", "metal_can"}
ATTRIBUTE_VALUES = {
    "deposit_mark_visibility": {"visible", "not_detected", "unclear"},
    "barcode_visibility": {"clear", "degraded", "not_detected", "unclear"},
    "label_condition": {"intact", "damaged", "missing", "not_visible", "unclear"},
    "deformation": {"intact", "light", "severe", "unclear"},
    "liquid_evidence": {"none_visible", "visible", "cannot_determine"},
    "occlusion": {"none", "partial", "heavy"},
    "truncated": {True, False},
}
CAPTURE_VALUES = {
    "environment": {"indoor", "outdoor"},
    "lighting": {"bright", "dim", "uneven"},
    "background": {"plain", "cluttered"},
    "composition": {"single", "batch", "negative"},
    "blur": {"none", "mild", "severe"},
    "glare": {"none", "mild", "severe"},
}
RVM_OUTCOMES = {"accepted", "rejected", "not_tested"}


@dataclass(frozen=True)
class ValidationIssue:
    level: str
    location: str
    message: str

    def format(self) -> str:
        return f"{self.level.upper():7} {self.location}: {self.message}"


def load_provenance(path: str | Path | None) -> dict[str, dict[str, Any]]:
    if path is None:
        return {}
    with Path(path).open("r", encoding="utf-8") as handle:
        content = json.load(handle)
    entries = content.get("sources", []) if isinstance(content, dict) else []
    return {
        entry["provenance_id"]: entry
        for entry in entries
        if isinstance(entry, dict) and isinstance(entry.get("provenance_id"), str)
    }


def validate_manifest(
    records: list[dict[str, Any]],
    *,
    images_root: str | Path | None = None,
    provenance: dict[str, dict[str, Any]] | None = None,
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    image_ids: dict[str, str] = {}
    annotation_ids: dict[str, str] = {}
    container_splits: dict[str, set[str]] = defaultdict(set)
    session_splits: dict[str, set[str]] = defaultdict(set)
    provenance = provenance or {}

    for index, record in enumerate(records, start=1):
        line = record.get("_manifest_line", index)
        location = f"line {line}"
        _validate_record_shape(record, location, issues)

        image_id = record.get("image_id")
        if isinstance(image_id, str):
            if image_id in image_ids:
                _error(issues, location, f"duplicate image_id; first seen at {image_ids[image_id]}")
            else:
                image_ids[image_id] = location

        image_path = record.get("image_path")
        if isinstance(image_path, str):
            path = PurePosixPath(image_path.replace("\\", "/"))
            if path.is_absolute() or ".." in path.parts:
                _error(issues, location, "image_path must be a safe relative path")
            elif images_root is not None and not (Path(images_root) / Path(*path.parts)).is_file():
                _error(issues, location, f"image file not found: {image_path}")

        source_type = record.get("source_type")
        if source_type == "external":
            provenance_id = record.get("provenance_id")
            if not isinstance(provenance_id, str) or not provenance_id:
                _error(issues, location, "external records require provenance_id")
            elif provenance and provenance_id not in provenance:
                _error(issues, location, f"unknown provenance_id: {provenance_id}")

        split = record.get("split")
        if split in {"train", "val", "test"}:
            session_id = record.get("session_id")
            if isinstance(session_id, str):
                session_splits[session_id].add(split)
            for container_id in record.get("container_ids", []):
                if isinstance(container_id, str):
                    container_splits[container_id].add(split)

        width, height = record.get("width"), record.get("height")
        container_values = record.get("container_ids", [])
        declared_containers = {
            value for value in container_values if isinstance(value, str)
        } if isinstance(container_values, list) else set()
        for object_index, obj in enumerate(record.get("objects", []), start=1):
            object_location = f"{location}, object {object_index}"
            if not isinstance(obj, dict):
                _error(issues, object_location, "object annotation must be an object")
                continue
            annotation_id = obj.get("annotation_id")
            if not isinstance(annotation_id, str) or not annotation_id:
                _error(issues, object_location, "annotation_id must be a non-empty string")
            elif annotation_id in annotation_ids:
                _error(
                    issues,
                    object_location,
                    f"duplicate annotation_id; first seen at {annotation_ids[annotation_id]}",
                )
            else:
                annotation_ids[annotation_id] = object_location

            if obj.get("class_name") not in DETECTION_CLASSES:
                _error(issues, object_location, "class_name must be plastic_bottle or metal_can")
            if obj.get("container_id") not in declared_containers:
                _error(issues, object_location, "container_id is not listed in record.container_ids")
            _validate_bbox(obj.get("bbox_xyxy"), width, height, object_location, issues)
            _validate_attributes(obj.get("attributes"), object_location, issues)
            if obj.get("rvm_outcome") not in RVM_OUTCOMES:
                _error(issues, object_location, f"rvm_outcome must be one of {sorted(RVM_OUTCOMES)}")

    for container_id, splits in sorted(container_splits.items()):
        if len(splits) > 1:
            _error(issues, f"container {container_id}", f"leaks across splits: {sorted(splits)}")
    for session_id, splits in sorted(session_splits.items()):
        if len(splits) > 1:
            _error(issues, f"session {session_id}", f"leaks across splits: {sorted(splits)}")
    return issues


def _validate_record_shape(
    record: dict[str, Any], location: str, issues: list[ValidationIssue]
) -> None:
    required_types: dict[str, type | tuple[type, ...]] = {
        "schema_version": str,
        "image_id": str,
        "image_path": str,
        "source_type": str,
        "source_name": str,
        "session_id": str,
        "width": int,
        "height": int,
        "capture": dict,
        "container_ids": list,
        "objects": list,
    }
    for field, expected_type in required_types.items():
        if field not in record:
            _error(issues, location, f"missing required field: {field}")
        elif not isinstance(record[field], expected_type) or isinstance(record[field], bool):
            _error(issues, location, f"{field} has the wrong type")
    if record.get("schema_version") != SCHEMA_VERSION:
        _error(issues, location, f"schema_version must be {SCHEMA_VERSION}")
    if record.get("source_type") not in SOURCE_TYPES:
        _error(issues, location, f"source_type must be one of {sorted(SOURCE_TYPES)}")
    if record.get("split") not in SPLITS:
        _error(issues, location, "split must be null, train, val, or test")
    for dimension in ("width", "height"):
        value = record.get(dimension)
        if isinstance(value, int) and not isinstance(value, bool) and value <= 0:
            _error(issues, location, f"{dimension} must be positive")
    container_ids = record.get("container_ids")
    if isinstance(container_ids, list):
        if any(not isinstance(value, str) or not value for value in container_ids):
            _error(issues, location, "container_ids must contain non-empty strings")
        if len(container_ids) != len(set(map(str, container_ids))):
            _error(issues, location, "container_ids contains duplicates")
    if record.get("source_type") == "team" and not record.get("collector_id"):
        _error(issues, location, "team records require collector_id")
    capture = record.get("capture")
    if isinstance(capture, dict):
        for name, allowed_values in CAPTURE_VALUES.items():
            if capture.get(name) not in allowed_values:
                _error(issues, location, f"capture.{name} must be one of {sorted(allowed_values)}")
        if not isinstance(capture.get("device_model"), str) or not capture.get("device_model"):
            _error(issues, location, "capture.device_model must be a non-empty string")


def _validate_bbox(
    bbox: Any,
    width: Any,
    height: Any,
    location: str,
    issues: list[ValidationIssue],
) -> None:
    if not isinstance(bbox, list) or len(bbox) != 4:
        _error(issues, location, "bbox_xyxy must contain four numbers")
        return
    if any(not isinstance(value, (int, float)) or isinstance(value, bool) for value in bbox):
        _error(issues, location, "bbox_xyxy must contain only numbers")
        return
    x1, y1, x2, y2 = bbox
    if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
        _error(issues, location, "bbox_xyxy has invalid coordinates")
    if isinstance(width, int) and isinstance(height, int) and (x2 > width or y2 > height):
        _error(issues, location, "bbox_xyxy extends beyond the image")


def _validate_attributes(
    attributes: Any, location: str, issues: list[ValidationIssue]
) -> None:
    if not isinstance(attributes, dict):
        _error(issues, location, "attributes must be an object")
        return
    for name, allowed_values in ATTRIBUTE_VALUES.items():
        if name not in attributes:
            _error(issues, location, f"missing attribute: {name}")
        elif attributes[name] not in allowed_values:
            display = sorted(map(str, allowed_values))
            _error(issues, location, f"{name} must be one of {display}")


def _error(issues: list[ValidationIssue], location: str, message: str) -> None:
    issues.append(ValidationIssue("error", location, message))
