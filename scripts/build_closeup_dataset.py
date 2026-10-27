"""Build the close-up classifier manifest from reviewed boxes; print distinct counts per split."""
import argparse
import collections
from dataclasses import asdict
import json
from pathlib import Path

from bcrs_vision.closeup_data import background_records, load_box_records, webcam_records


def counts(records):
    table = collections.defaultdict(lambda: {"boxes": 0, "groups": set()})
    for r in records:
        cell = table[(r.split, r.label)]
        cell["boxes"] += 1
        cell["groups"].add(r.group)
    return {f"{split}/{label}": {"boxes": c["boxes"], "distinct_groups": len(c["groups"])}
            for (split, label), c in sorted(table.items())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-root", type=Path, default=Path("data"))
    parser.add_argument("--annotations", type=Path, default=Path("data/annotations"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/closeup-v1"))
    parser.add_argument("--webcam-clips", type=Path, default=Path("data/webcam-train"),
                        help="User-recorded webcam training clips (never the check clips)")
    args = parser.parse_args()
    a = args.annotations
    records = load_box_records(a / "container-drive-v1.jsonl", a / "drive-2026-10-26-queue.jsonl",
                               a / "c04-next-draft.jsonl", args.images_root)
    records += background_records(records, args.images_root)
    if args.webcam_clips.exists():
        records += webcam_records(args.webcam_clips, args.images_root)
    table = counts(records)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "manifest.json").write_text(json.dumps(
        {"records": [asdict(r) for r in records], "counts": table}, indent=2), encoding="utf-8")
    print(f"{'split/class':28} boxes  distinct groups")
    for key, c in table.items():
        print(f"{key:28} {c['boxes']:5}  {c['distinct_groups']:5}")


if __name__ == "__main__":
    main()
