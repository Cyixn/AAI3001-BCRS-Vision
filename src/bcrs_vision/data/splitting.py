from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Any


class _DisjointSet:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def assign_splits(
    records: list[dict[str, Any]],
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 3001,
) -> list[dict[str, Any]]:
    ratios = {"train": train_ratio, "val": val_ratio, "test": test_ratio}
    if any(value < 0 for value in ratios.values()) or abs(sum(ratios.values()) - 1.0) > 1e-9:
        raise ValueError("split ratios must be non-negative and sum to 1")
    if not records:
        return []

    groups = _connected_components(records)
    targets = {name: ratio * len(records) for name, ratio in ratios.items()}
    counts = {name: 0 for name in ratios}

    def stable_tie_breaker(indices: list[int]) -> str:
        image_ids = "|".join(sorted(str(records[index].get("image_id", index)) for index in indices))
        return hashlib.sha256(f"{seed}|{image_ids}".encode()).hexdigest()

    components = sorted(groups.values(), key=lambda value: (-len(value), stable_tie_breaker(value)))
    assignments: dict[int, str] = {}
    for component in components:
        active_splits = [name for name, ratio in ratios.items() if ratio > 0]
        destination = min(
            active_splits,
            key=lambda name: (
                counts[name] / targets[name] if targets[name] else float("inf"),
                counts[name],
                -targets[name],
                name,
            ),
        )
        for index in component:
            assignments[index] = destination
        counts[destination] += len(component)

    output: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        copy = {key: value for key, value in record.items() if key != "_manifest_line"}
        copy["split"] = assignments[index]
        output.append(copy)
    return output


def _connected_components(records: list[dict[str, Any]]) -> dict[int, list[int]]:
    disjoint = _DisjointSet(len(records))
    seen: dict[tuple[str, str], int] = {}
    for index, record in enumerate(records):
        keys = [("session", str(record.get("session_id", "")))]
        keys.extend(("container", str(value)) for value in record.get("container_ids", []))
        for key in keys:
            if not key[1]:
                continue
            if key in seen:
                disjoint.union(index, seen[key])
            else:
                seen[key] = index
    groups: dict[int, list[int]] = defaultdict(list)
    for index in range(len(records)):
        groups[disjoint.find(index)].append(index)
    return dict(groups)
