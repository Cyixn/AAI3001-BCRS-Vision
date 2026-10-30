"""Audit the official RECYCLE archive and prepare a local can-shape experiment.

Images/labels remain under ignored data/. Dataset licence is unspecified by the
inspected publisher pages; do not infer permission to redistribute the images.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import shutil
import tarfile

import numpy as np
from PIL import Image

SOURCE = "https://web.cecs.pdx.edu/~singh/rcyc-web/recycle_data_shuffled.tar.gz"
# Checked against publisher class descriptions and a training-only contact sheet.
LABELS = {2: "intact", 3: "crushed"}


def difference_hash(image: Image.Image) -> int:
    gray = np.asarray(image.convert("L").resize((17, 16)))
    return int.from_bytes(np.packbits(gray[:, 1:] > gray[:, :-1]).tobytes(), "big")


def group_similar(records: list[dict], hashes: list[int], distance: int = 8) -> dict:
    """Conservative 256-bit near-duplicate groups, not physical-can identities."""
    parents = list(range(len(records)))
    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    for i, value in enumerate(hashes):
        for j in range(i):
            if (value ^ hashes[j]).bit_count() <= distance:
                parents[find(i)] = find(j)
    groups = defaultdict(list)
    for i, record in enumerate(records):
        group = f"psu-near-{find(i):05d}"
        record["capture_group"] = group
        groups[group].append(record)
    return groups


def prepare(root: Path) -> dict:
    archive_path = root / "recycle_data_shuffled.tar.gz"
    source_path = root / "recycle_data_shuffled.npz"
    if not source_path.exists():
        with tarfile.open(archive_path) as archive:
            member = archive.getmember("recycle_data_shuffled.npz")
            if not member.isfile():
                raise ValueError("Expected one regular NPZ file")
            with archive.extractfile(member) as source, source_path.open("wb") as target:
                shutil.copyfileobj(source, target)
    records, hashes, source_counts = [], [], {}
    images = root / "images"
    images.mkdir(exist_ok=True)
    with np.load(source_path, allow_pickle=False) as data:
        for split in ("train", "test"):
            x, y = data[f"x_{split}"], data[f"y_{split}"].ravel()
            if x.shape != (len(y), 128, 128, 3) or x.dtype != np.uint8:
                raise ValueError("Unexpected source shape/dtype; review before training")
            source_counts[split] = dict(Counter(map(int, y)))
            for index in np.flatnonzero(np.isin(y, list(LABELS))):
                pixels = x[index]
                image = Image.fromarray(pixels)
                path = images / f"{split}-{index:05d}.png"
                image.save(path)
                records.append({"path": path.as_posix(), "source_split": split,
                                "source_index": int(index), "source_label": int(y[index]),
                                "label": LABELS[int(y[index])],
                                "sha256": hashlib.sha256(pixels.tobytes()).hexdigest()})
                hashes.append(difference_hash(image))
    groups = group_similar(records, hashes)
    test_groups = {key for key, rows in groups.items() if any(r["source_split"] == "test" for r in rows)}
    # Remove development images linked to original test images, never move test images.
    pool = {key: rows for key, rows in groups.items() if key not in test_groups}
    rng, validation = random.Random(3001), set()
    for label in LABELS.values():
        keys = sorted(key for key, rows in pool.items() if {r["label"] for r in rows} == {label})
        rng.shuffle(keys)
        validation.update(keys[:round(len(keys) * .2)])
    included, excluded = [], []
    for record in records:
        group = record["capture_group"]
        if len({r["label"] for r in groups[group]}) > 1:
            excluded.append({**record, "reason": "conflicting_near_duplicate_labels"})
        elif record["source_split"] == "train" and group in test_groups:
            excluded.append({**record, "reason": "near_duplicate_of_test"})
        else:
            record["split"] = "test" if record["source_split"] == "test" else "validation" if group in validation else "train"
            included.append(record)
    with archive_path.open("rb") as handle:
        archive_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    report = {"source": SOURCE, "archive_sha256": archive_hash, "seed": 3001,
              "license": "Not specified on inspected publisher pages; local research experiment only; redistribution not cleared",
              "container_class": "metal_can", "source_counts": source_counts,
              "label_mapping": LABELS, "near_duplicate_hash": "256-bit difference hash, Hamming distance <= 8",
              "exact_duplicate_images": len(records)-len({r["sha256"] for r in records}),
              "near_duplicate_groups": len(groups), "excluded": excluded,
              "split_counts": {split: dict(Counter(r["label"] for r in included if r["split"] == split))
                               for split in ("train", "validation", "test")},
              "limitations": "Physical item IDs are unavailable. Near-duplicate grouping does not establish unseen-can or unseen-product independence. "
                             "Both classes share a studio background. Intact means source non-crushed category, not damage-free.",
              "records": included}
    (root / "manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/external/condition-public/psu"))
    args = parser.parse_args()
    report = prepare(args.root)
    print(json.dumps({key: report[key] for key in ("split_counts", "exact_duplicate_images", "near_duplicate_groups")}, indent=2))
