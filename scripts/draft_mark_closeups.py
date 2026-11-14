"""Draft a mark-review queue for the Drive close-ups that no mark review covers yet.

Photos are grouped by physical container: shots taken at most 8 s apart, joined with
any shot showing the same barcode. Groups that touch the mark holdout are left out.
Each photo is saved upright without metadata. Boxes the deployed mark model scores at
0.5 or more (scanner setup) become a draft for `bcrs_vision.mark_workbench`, which a
person must confirm. Drafts carry model bias; never treat them as labels.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bcrs_vision.mark_preview import MarkPreview  # noqa: E402

DATA = ROOT / "data"
CLOSEUPS = DATA / "interim/drive-2026-10-26/BCRS_Logo_Collation (Close-Up)"
REVIEWED = ("deposit-mark-oct1-first-pass", "deposit-mark-c04-review", "deposit-mark-drive-review")
HOLDOUT = DATA / "annotations/deposit-mark-holdout-2026-11-14.jsonl"


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def capture_time(image: Image.Image) -> datetime | None:
    exif = image.getexif()
    value = exif.get_ifd(0x8769).get(36867) or exif.get(306)
    return datetime.strptime(value, "%Y:%m:%d %H:%M:%S") if value else None


def barcodes(image: Image.Image) -> list[str]:
    import zxingcpp
    gray = image.convert("L")
    gray.thumbnail((2000, 2000))
    return sorted({r.text for r in zxingcpp.read_barcodes(gray) if r.format.name in ("EAN13", "EAN8", "UPCA", "UPCE")})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, default=ROOT / "runs/detect/deposit-mark-oct1-v3-960/weights/best.pt")
    parser.add_argument("--device", default="0")
    parser.add_argument("--images", default="interim/bcrs-mark-review-closeups-2026-11-14")
    parser.add_argument("--queue", type=Path, default=DATA / "annotations/deposit-mark-closeups-2026-11-14-review.jsonl")
    args = parser.parse_args()
    if args.queue.exists():
        raise FileExistsError(f"review queue already exists: {args.queue}")

    reviewed = {row["filename"].lower() for name in REVIEWED for row in jsonl(DATA / f"annotations/{name}.jsonl")}
    holdout = {Path(row["path"]).name for row in jsonl(HOLDOUT)}
    photos = {}
    for path in sorted(CLOSEUPS.iterdir()):
        with Image.open(path) as opened:
            when = capture_time(opened)
            upright = ImageOps.exif_transpose(opened).convert("RGB")
        photos[path.name] = {"path": path, "time": when, "image": upright, "codes": barcodes(upright)}

    parent = {name: name for name in photos}

    def find(name: str) -> str:
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    timed = sorted((p["time"], name) for name, p in photos.items() if p["time"])
    for (t1, a), (t2, b) in zip(timed, timed[1:]):
        if (t2 - t1).total_seconds() <= 8:
            parent[find(a)] = find(b)
    by_code = defaultdict(list)
    for name, p in photos.items():
        for code in p["codes"]:
            by_code[code].append(name)
    for names in by_code.values():
        for name in names[1:]:
            parent[find(name)] = find(names[0])
    held_roots = {find(name) for name in holdout if name in photos}
    group_ids = {root: f"CU-{i:03d}" for i, root in enumerate(sorted({find(n) for n in photos}), 1)}

    model = MarkPreview(args.weights, confidence=0.25, input_size=1280, rotated_fallback=True,
                        split_fallback=True, device=args.device)
    out_dir = DATA / args.images
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for name, p in photos.items():
        if name.lower() in reviewed or find(name) in held_roots:
            continue
        target = out_dir / f"{Path(name).stem}.jpg"
        buffer = io.BytesIO()
        p["image"].save(buffer, "JPEG", quality=95)
        target.write_bytes(buffer.getvalue())
        marks = [m for m in model.predict(buffer.getvalue())["marks"] if m["confidence"] >= 0.5]
        records.append({
            "image_id": f"CU-MARK-{len(records) + 1:03d}",
            "filename": name,
            "image_path": target.relative_to(DATA).as_posix(),
            "source_sha256": hashlib.sha256(p["path"].read_bytes()).hexdigest(),
            "physical_container_id": group_ids[find(name)],
            "physical_container_ids": [group_ids[find(name)]],
            "split_group_id": group_ids[find(name)],
            "barcodes": p["codes"],
            "capture_time": p["time"].isoformat() if p["time"] else None,
            "width": p["image"].width, "height": p["image"].height,
            "status": "positive" if marks else "negative",
            "review_status": "assistant_first_pass",
            "proposal_confidences": [m["confidence"] for m in marks],
            "boxes_xyxy": [m["bbox_xyxy"] for m in marks],
            "notes": "",
        })
        print(name, len(marks), flush=True)
    args.queue.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    print(f"{len(records)} photos, {sum(r['status'] == 'positive' for r in records)} drafted with a mark, "
          f"{len(set(r['split_group_id'] for r in records))} groups -> {args.queue}")


if __name__ == "__main__":
    main()
