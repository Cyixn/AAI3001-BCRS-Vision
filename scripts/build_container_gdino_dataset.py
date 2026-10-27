"""Build the YOLO datasets for the Grounding DINO comparison.

base:  container-drive-v1 + checked drive-queue boxes reviewed after v1 (train only).
gdino: base + single-box Kaggle photos + user-confirmed logo close-up crops (train only).
catalog: gdino + skipped logo close-ups typed by the user's product-list check (train only).
negatives: catalog + webcam frames with no container, as images without boxes (train only).
Val and test are exactly those of container-drive-v1.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from PIL import Image

from bcrs_vision.data.yolo import export_yolo_dataset
from bcrs_vision.grounding_labels import crop_around, kaggle_records, upright
from seed_logo_closeup_queue import read_jsonl, test_barcodes


def base_records(v1: list[dict], queue: list[dict], excluded_barcodes: set[str]) -> list[dict]:
    held_out = {c for r in v1 if r["split"] in ("val", "test") for c in r["container_ids"]}
    in_v1 = {r["image_path"] for r in v1}
    records = list(v1)
    for row in queue:
        group = row["group"]
        if (row["status"] != "checked" or not row.get("bbox_xyxy") or row["image_path"] in in_v1
                or group in held_out or (group.startswith("bc-") and group[3:] in excluded_barcodes)):
            continue
        container = row.get("container_id") or group
        records.append({
            "image_id": row["image_id"], "image_path": row["image_path"], "width": row["width"],
            "height": row["height"], "collector_id": row["collector_id"], "container_ids": [container],
            "session_id": f"drive-queue-{group}",
            "objects": [{"class_name": row["class_name"], "bbox_xyxy": row["bbox_xyxy"], "container_id": container}],
            "review_status": "reviewed", "split": "train"})
    return records


def balance_cans(records: list[dict], min_share: float = 1 / 3) -> list[dict]:
    """Repeat train can images (new image ids) until cans are at least min_share of train boxes."""
    train = [r for r in records if r["split"] == "train"]
    cans = [r for r in train if any(o["class_name"] == "metal_can" for o in r["objects"])]
    n_can = sum(o["class_name"] == "metal_can" for r in train for o in r["objects"])
    n_all = sum(len(r["objects"]) for r in train)
    copies, k = [], 0
    while cans and n_can / n_all < min_share:
        source = cans[k % len(cans)]
        copies.append({**source, "image_id": f"{source['image_id']}-r{k // len(cans) + 2}"})
        n_can += sum(o["class_name"] == "metal_can" for o in source["objects"])
        n_all += len(source["objects"])
        k += 1
    return records + copies


def leak_problems(records: list[dict], hashes: dict[str, str]) -> list[str]:
    test_hashes = {hashes[r["image_id"]] for r in records if r["split"] == "test"}
    problems = [f"train image {r['image_id']} has a test sha256" for r in records
                if r["split"] == "train" and hashes[r["image_id"]] in test_hashes]
    splits: dict[str, set] = {}
    for r in records:
        for c in r["container_ids"]:
            splits.setdefault(c, set()).add(r["split"])
    return problems + [f"container {c} crosses splits {sorted(s)}" for c, s in splits.items() if len(s) > 1]


def logo_records(queue: list[dict], detections: dict[str, dict], images_root: Path, crops_dir: Path,
                 counts: Counter) -> list[dict]:
    crops_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for row in queue:
        if row["status"] != "checked":
            counts[f"logo_{row['status']}"] += 1
            continue
        others = [b["bbox_xyxy"] for b in detections[row["image_path"]]["boxes"]]
        result = crop_around(row["bbox_xyxy"], others, row["width"], row["height"])
        if result is None:
            counts["logo_other_container_in_crop"] += 1
            continue
        crop, inside = result
        target = crops_dir / f"{row['image_id']}.jpg"
        upright(images_root / row["image_path"]).crop(tuple(crop)).save(target, quality=95)
        container = f"LOGO-{row['group']}"
        records.append({
            "image_id": row["image_id"], "image_path": target.relative_to(images_root).as_posix(),
            "width": crop[2] - crop[0], "height": crop[3] - crop[1], "collector_id": "LOGO",
            "container_ids": [container], "session_id": "logo-closeups",
            "objects": [{"class_name": row["class_name"], "bbox_xyxy": inside, "container_id": container}],
            "review_status": "reviewed", "source_image_path": row["image_path"], "split": "train"})
        counts[f"logo_kept_{row['class_name']}"] += 1
    return records


def catalog_logo_rows(queue: list[dict], catalog: list[dict], detections: dict[str, dict],
                      excluded_barcodes: set[str]) -> list[dict]:
    """Skipped close-ups whose type the user checked in the product list.

    Type comes from the catalog entry; the box is the largest Grounding DINO box (the held container).
    Test products and photos listed under two types are left out.
    """
    types: dict[str, set] = {}
    for entry in catalog:
        for path in entry["evidence_images"]:
            key = path.removeprefix("data/")
            types.setdefault(key, set()).add(
                None if entry["barcode"] in excluded_barcodes else entry["container_class"])
    rows = []
    for row in queue:
        found = types.get(row["image_path"], set())
        boxes = detections.get(row["image_path"], {}).get("boxes", [])
        if row["status"] != "skip" or len(found) != 1 or None in found or not boxes:
            continue
        box = max((b["bbox_xyxy"] for b in boxes), key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        rows.append({**row, "status": "checked", "class_name": found.pop(), "bbox_xyxy": box})
    return rows


def negative_records(frames_dir: Path, images_root: Path) -> list[dict]:
    """Webcam frames with no container (one subfolder per clip): train images with no boxes."""
    records = []
    for path in sorted(frames_dir.glob("*/*.jpg")):
        clip = path.parent.name
        with Image.open(path) as image:
            width, height = image.size
        records.append({
            "image_id": f"neg-{clip}-{path.stem}", "image_path": path.relative_to(images_root).as_posix(),
            "width": width, "height": height, "collector_id": "NEG", "container_ids": [f"neg-{clip}"],
            "session_id": f"neg-{clip}", "objects": [], "review_status": "reviewed", "split": "train"})
    return records


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("base", "gdino", "catalog", "negatives"), required=True)
    parser.add_argument("--negative-frames", type=Path, default=Path("data/interim/no-container-frames/train"))
    parser.add_argument("--catalog", type=Path, default=Path("src/bcrs_vision/product_catalog.json"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--images-root", type=Path, default=Path("data"))
    parser.add_argument("--annotations", type=Path, default=Path("data/annotations"))
    parser.add_argument("--kaggle-manifest", type=Path, default=Path("data/external/drinking-waste/manifest.json"))
    parser.add_argument("--kaggle-detections", type=Path,
                        default=Path("data/external/drinking-waste/grounding-dino.jsonl"))
    parser.add_argument("--logo-detections", type=Path,
                        default=Path("data/interim/drive-2026-10-26/logo-grounding-dino.jsonl"))
    args = parser.parse_args()
    output = args.output or Path(f"data/processed/container-drive-v2-{args.variant}")
    root = args.images_root.resolve()
    a = args.annotations
    v1 = read_jsonl(a / "container-drive-v1.jsonl")
    excluded = test_barcodes(v1, root)
    records = base_records(v1, read_jsonl(a / "drive-2026-10-26-queue.jsonl"), excluded)
    counts: Counter = Counter()
    if args.variant in ("gdino", "catalog", "negatives"):
        test_hashes = {sha256(root / r["image_path"]) for r in v1 if r["split"] == "test"}
        detections = {d["path"]: d for d in read_jsonl(args.kaggle_detections)}
        manifest = json.loads(args.kaggle_manifest.read_text(encoding="utf-8"))
        kaggle, kaggle_counts = kaggle_records(manifest, detections, test_hashes, root)
        counts.update({f"kaggle_{k}": v for k, v in kaggle_counts.items()})
        logo_detections = {d["path"]: d for d in read_jsonl(args.logo_detections)}
        logo_queue = read_jsonl(a / "logo-closeups-queue.jsonl")
        if args.variant in ("catalog", "negatives"):
            catalog = json.loads(args.catalog.read_text(encoding="utf-8"))
            logo_queue += catalog_logo_rows(logo_queue, catalog, logo_detections, excluded)
        records += kaggle + logo_records(logo_queue, logo_detections, root, root / "interim" / "logo-crops", counts)
        if args.variant == "negatives":
            negatives = negative_records(args.negative_frames.resolve(), root)
            counts["negative_frames"] = len(negatives)
            records += negatives
    before = len(records)
    records = balance_cans(records)
    counts["can_copies"] = len(records) - before
    hashes = {r["image_id"]: sha256(root / r.get("source_image_path", r["image_path"])) for r in records}
    problems = leak_problems(records, hashes)
    if problems:
        raise SystemExit("leakage:\n" + "\n".join(problems[:20]))
    export_yolo_dataset(records, root, output)
    report = {"variant": args.variant, "images": dict(Counter(r["split"] for r in records)),
              "boxes": dict(sorted(Counter(f"{r['split']}/{o['class_name']}"
                                           for r in records for o in r["objects"]).items())),
              "counts": dict(counts), "test_barcodes": sorted(excluded), "leak_checks": "passed"}
    (output / "build_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
