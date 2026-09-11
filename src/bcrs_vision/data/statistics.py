from __future__ import annotations

from collections import Counter
from typing import Any


def dataset_statistics(records: list[dict[str, Any]]) -> dict[str, Any]:
    classes: Counter[str] = Counter()
    sources: Counter[str] = Counter()
    splits: Counter[str] = Counter()
    attribute_values: dict[str, Counter[str]] = {}
    capture_slices: dict[str, Counter[str]] = {}
    containers: set[str] = set()
    sessions: set[str] = set()
    annotations = 0

    for record in records:
        sources[str(record.get("source_type", "unknown"))] += 1
        splits[str(record.get("split") or "unassigned")] += 1
        sessions.add(str(record.get("session_id", "unknown")))
        containers.update(map(str, record.get("container_ids", [])))
        for name, value in record.get("capture", {}).items():
            if name != "device_model":
                capture_slices.setdefault(name, Counter())[str(value)] += 1
        for obj in record.get("objects", []):
            annotations += 1
            classes[str(obj.get("class_name", "unknown"))] += 1
            for name, value in obj.get("attributes", {}).items():
                attribute_values.setdefault(name, Counter())[str(value)] += 1

    return {
        "images": len(records),
        "annotations": annotations,
        "physical_containers": len(containers),
        "capture_sessions": len(sessions),
        "images_by_source_type": dict(sorted(sources.items())),
        "images_by_split": dict(sorted(splits.items())),
        "objects_by_class": dict(sorted(classes.items())),
        "attribute_values": {
            name: dict(sorted(values.items())) for name, values in sorted(attribute_values.items())
        },
        "capture_slices": {
            name: dict(sorted(values.items())) for name, values in sorted(capture_slices.items())
        },
    }


def statistics_markdown(stats: dict[str, Any]) -> str:
    lines = [
        "# Dataset summary",
        "",
        f"- Images: {stats['images']}",
        f"- Object annotations: {stats['annotations']}",
        f"- Physical containers: {stats['physical_containers']}",
        f"- Capture sessions: {stats['capture_sessions']}",
    ]
    for heading, key in (
        ("Images by split", "images_by_split"),
        ("Images by source", "images_by_source_type"),
        ("Objects by class", "objects_by_class"),
    ):
        lines.extend(["", f"## {heading}", ""])
        values = stats[key]
        lines.extend(f"- {name}: {count}" for name, count in values.items())
    lines.extend(["", "## Attribute labels", ""])
    for attribute, values in stats["attribute_values"].items():
        lines.append(f"- {attribute}: " + ", ".join(f"{name}={count}" for name, count in values.items()))
    lines.extend(["", "## Capture conditions", ""])
    for attribute, values in stats["capture_slices"].items():
        lines.append(f"- {attribute}: " + ", ".join(f"{name}={count}" for name, count in values.items()))
    return "\n".join(lines) + "\n"
