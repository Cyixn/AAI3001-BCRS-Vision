"""Seed a workbench queue for the BCRS-logo close-ups from Grounding DINO boxes.

The user confirms each row (type and box) in the annotation workbench; only `checked` rows are trained on.
Groups whose barcode matches a test-split product are left out.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from PIL import Image

from bcrs_vision.grounding_labels import pick_held_box, upright
from seed_drive_annotation_queue import assign_groups, read_barcode, taken_at

LOGO_FOLDER = "interim/drive-2026-10-26/BCRS_Logo_Collation (Close-Up)"
SHEET_NAME = "logo-closeups-test-products.jpg"
SKIP_NOTE = f"Skip if this is a test product (see data/annotations/{SHEET_NAME})."


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_barcodes(v1_records: list[dict], images_root: Path) -> set[str]:
    """Barcodes of test-split products: recorded bc- ids plus any decoded from the test photos."""
    codes = {c[3:] for r in v1_records if r["split"] == "test" for c in r["container_ids"] if c.startswith("bc-")}
    for record in v1_records:
        if record["split"] == "test":
            code = read_barcode(upright(images_root / record["image_path"]))
            if code:
                codes.add(code)
    return codes


def test_product_sheet(v1_records: list[dict], images_root: Path, output: Path) -> None:
    """One crop per test product, so the reviewer can recognise and skip them."""
    seen = {}
    for record in v1_records:
        if record["split"] == "test" and record["container_ids"][0] not in seen:
            seen[record["container_ids"][0]] = record
    tiles = []
    for record in seen.values():
        tile = upright(images_root / record["image_path"]).crop(tuple(record["objects"][0]["bbox_xyxy"]))
        tile.thumbnail((220, 300))
        tiles.append(tile)
    sheet = Image.new("RGB", (220 * 7, 300 * 2), "white")
    for index, tile in enumerate(tiles):
        sheet.paste(tile, (220 * (index % 7), 300 * (index // 7)))
    sheet.save(output, quality=90)


def build_logo_queue(photos: list[dict], detections: dict[str, dict], excluded_barcodes: set[str],
                     images_root: Path) -> list[dict]:
    excluded_groups = {p["group"] for p in photos if p.get("barcode") in excluded_barcodes}
    excluded_groups |= {f"bc-{code}" for code in excluded_barcodes}
    rows = []
    for photo in photos:
        if photo["group"] in excluded_groups:
            continue
        key = Path(photo["path"]).relative_to(images_root).as_posix()
        boxes = detections[key]["boxes"]
        index = pick_held_box(boxes, photo["width"], photo["height"])
        held = boxes[index] if index is not None else None
        rows.append({
            "image_path": key, "filename": Path(key).name, "group": photo["group"],
            "group_source": photo["group_source"], "collector_id": "LOGO",
            "width": photo["width"], "height": photo["height"], "status": "pending",
            "class_name": held["class_name"] if held else None,
            "bbox_xyxy": held["bbox_xyxy"] if held else None,
            "box_origin": "grounding_dino" if held else "none",
            "suggestion_confidence": held["score"] if held else None,
            "attributes": {}, "pilot_image_id": None, "container_id": None, "session_id": None,
            "notes": SKIP_NOTE + ("" if held else " No box found: draw one or skip."),
        })
    # Likely cans first; within each tier, one photo per group per round.
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    can_groups = {g for g, items in groups.items() if any(r["class_name"] == "metal_can" for r in items)}
    ordered = []
    for tier in (sorted(can_groups), sorted(set(groups) - can_groups)):
        for round_index in range(max((len(groups[g]) for g in tier), default=0)):
            ordered += [groups[g][round_index] for g in tier if round_index < len(groups[g])]
    for number, row in enumerate(ordered, 1):
        row["image_id"] = f"LOGO-1027-{number:03d}"
    return ordered


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-root", type=Path, default=Path("data"))
    parser.add_argument("--detections", type=Path,
                        default=Path("data/interim/drive-2026-10-26/logo-grounding-dino.jsonl"))
    parser.add_argument("--v1", type=Path, default=Path("data/annotations/container-drive-v1.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/annotations/logo-closeups-queue.jsonl"))
    args = parser.parse_args()
    root = args.images_root.resolve()
    detections = {d["path"]: d for d in read_jsonl(args.detections)}
    photos = []
    for key, found in sorted(detections.items()):
        path = root / key
        with Image.open(path) as opened:
            stamp = taken_at(path, opened)
        photos.append({"path": path, "folder": LOGO_FOLDER, "collector": "LOGO", "width": found["width"],
                       "height": found["height"], "time": stamp, "barcode": read_barcode(upright(path))})
    assign_groups(photos)
    v1 = read_jsonl(args.v1)
    excluded = test_barcodes(v1, root)
    rows = build_logo_queue(photos, detections, excluded, root)
    test_product_sheet(v1, root, args.output.parent / SHEET_NAME)
    args.output.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(json.dumps({"photos": len(photos), "queued": len(rows), "groups": len({r["group"] for r in rows}),
                      "test_barcodes": sorted(excluded),
                      "photos_with_barcode": sum(1 for p in photos if p["barcode"]),
                      "no_box": sum(1 for r in rows if r["bbox_xyxy"] is None)}, indent=2))


if __name__ == "__main__":
    main()
