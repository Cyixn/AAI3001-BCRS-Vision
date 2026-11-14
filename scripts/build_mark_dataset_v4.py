"""Build the v4 BCRS mark dataset from every human-reviewed mark file.

Sources: the October, C04 and Drive mark reviews, plus the 2026-11-14 close-up review.
Photos are grouped by physical container (review group, shots at most 8 s apart, shared
barcode). Groups touching the frozen mark holdout are dropped; about 15% of the other
groups (seeded) form the validation split. Images are saved upright, matching the boxes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from draft_mark_closeups import DATA, HOLDOUT, barcodes, capture_time, jsonl  # noqa: E402

REVIEWS = ("deposit-mark-oct1-first-pass", "deposit-mark-c04-review", "deposit-mark-drive-review",
           "deposit-mark-closeups-2026-11-14-review")
DRIVE = DATA / "interim/drive-2026-10-26"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=DATA / "processed/deposit-mark-v4")
    parser.add_argument("--seed", type=int, default=3001)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    sources = {p.name.lower(): p for p in DRIVE.rglob("*") if p.is_file()}
    rows = []
    for review in REVIEWS:
        for row in jsonl(DATA / f"annotations/{review}.jsonl"):
            if row.get("review_status") not in (None, "reviewed") or row["status"] not in ("positive", "negative"):
                continue  # C04 rows predate review_status; skipped photos are left out.
            source = sources[row["filename"].lower()]
            data = source.read_bytes()
            if hashlib.sha256(data).hexdigest() != row["source_sha256"]:
                raise ValueError(f"source changed: {source}")
            with Image.open(source) as opened:
                when = capture_time(opened)
                image = ImageOps.exif_transpose(opened).convert("RGB")
            if image.size != (row["width"], row["height"]):
                raise ValueError(f"size differs from review: {source}")
            rows.append({**row, "review": review, "source": source, "time": when, "image": image,
                         "codes": row.get("barcodes") or barcodes(image)})
    if len({r["source"] for r in rows}) != len(rows):
        raise ValueError("a photo appears in two reviews")

    parent = list(range(len(rows)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(indices: list[int]) -> None:
        for i in indices[1:]:
            parent[find(i)] = find(indices[0])

    keys = defaultdict(list)
    for i, r in enumerate(rows):
        keys[("group", r["split_group_id"])].append(i)
        for code in r["codes"]:
            keys[("code", code)].append(i)
    for members in keys.values():
        join(members)
    timed = sorted((r["time"], i) for i, r in enumerate(rows) if r["time"])
    for (t1, a), (t2, b) in zip(timed, timed[1:]):
        if (t2 - t1).total_seconds() <= 8:
            join([a, b])

    holdout = {row["sha256"] for row in jsonl(HOLDOUT)}
    held = {find(i) for i, r in enumerate(rows) if r["source_sha256"] in holdout}
    groups = sorted({find(i) for i in range(len(rows))} - held)
    random.Random(args.seed).shuffle(groups)
    val = set(groups[:round(args.val_fraction * len(groups))])

    summary = defaultdict(lambda: {"images": 0, "positive": 0, "boxes": 0, "groups": set()})
    for i, r in enumerate(rows):
        if find(i) in held:
            continue
        split = "val" if find(i) in val else "train"
        stem = Path(r["filename"]).stem.replace(" ", "_")
        (args.output / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.output / "labels" / split).mkdir(parents=True, exist_ok=True)
        image_path = args.output / "images" / split / f"{stem}.jpg"
        if image_path.exists():
            raise FileExistsError(image_path)
        r["image"].save(image_path, "JPEG", quality=95)
        w, h = r["width"], r["height"]
        (args.output / "labels" / split / f"{stem}.txt").write_text("".join(
            f"0 {(x1 + x2) / (2 * w):.6f} {(y1 + y2) / (2 * h):.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n"
            for x1, y1, x2, y2 in r["boxes_xyxy"]), encoding="utf-8")
        s = summary[split]
        s["images"] += 1
        s["positive"] += r["status"] == "positive"
        s["boxes"] += len(r["boxes_xyxy"])
        s["groups"].add(find(i))
    report = {split: {**s, "groups": len(s["groups"])} for split, s in summary.items()}
    report["dropped_for_holdout"] = sum(find(i) in held for i in range(len(rows)))
    (args.output / "dataset.yaml").write_text(
        f"path: {args.output.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: bcrs_deposit_mark\n",
        encoding="utf-8")
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
