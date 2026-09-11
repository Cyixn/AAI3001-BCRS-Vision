from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from .manifest import ManifestError, read_manifest, write_manifest
from .splitting import assign_splits
from .statistics import dataset_statistics, statistics_markdown
from .validation import load_provenance, validate_manifest
from .yolo import export_yolo_dataset


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bcrs-data", description="BCRS Vision dataset tools")
    commands = parser.add_subparsers(dest="command", required=True)

    validate = commands.add_parser("validate", help="validate a JSONL manifest")
    validate.add_argument("manifest", type=Path)
    validate.add_argument("--images-root", type=Path)
    validate.add_argument("--provenance", type=Path)

    split = commands.add_parser("split", help="assign leakage-safe dataset splits")
    split.add_argument("manifest", type=Path)
    split.add_argument("output", type=Path)
    split.add_argument("--train", type=float, default=0.70)
    split.add_argument("--val", type=float, default=0.15)
    split.add_argument("--test", type=float, default=0.15)
    split.add_argument("--seed", type=int, default=3001)

    stats = commands.add_parser("stats", help="summarise a manifest")
    stats.add_argument("manifest", type=Path)
    stats.add_argument("--format", choices=("json", "markdown"), default="markdown")
    stats.add_argument("--output", type=Path)

    yolo = commands.add_parser("export-yolo", help="materialise a YOLO detection dataset")
    yolo.add_argument("manifest", type=Path)
    yolo.add_argument("images_root", type=Path)
    yolo.add_argument("output_dir", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        records = read_manifest(args.manifest)
        if args.command == "validate":
            issues = validate_manifest(
                records,
                images_root=args.images_root,
                provenance=load_provenance(args.provenance),
            )
            for issue in issues:
                print(issue.format())
            if issues:
                print(f"Validation failed with {len(issues)} error(s).")
                return 1
            print(f"Valid manifest: {len(records)} image record(s).")
            return 0
        if args.command == "split":
            issues = validate_manifest(records)
            if issues:
                for issue in issues:
                    print(issue.format())
                return 1
            split_records = assign_splits(
                records,
                train_ratio=args.train,
                val_ratio=args.val,
                test_ratio=args.test,
                seed=args.seed,
            )
            write_manifest(split_records, args.output)
            print(f"Wrote {len(split_records)} records to {args.output}.")
            return 0
        if args.command == "stats":
            issues = validate_manifest(records)
            if issues:
                for issue in issues:
                    print(issue.format())
                return 1
            stats = dataset_statistics(records)
            output = (
                json.dumps(stats, indent=2, sort_keys=True) + "\n"
                if args.format == "json"
                else statistics_markdown(stats)
            )
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(output, encoding="utf-8", newline="\n")
                print(f"Wrote statistics to {args.output}.")
            else:
                print(output, end="")
            return 0
        if args.command == "export-yolo":
            issues = validate_manifest(records, images_root=args.images_root)
            if issues:
                for issue in issues:
                    print(issue.format())
                return 1
            export_yolo_dataset(records, args.images_root, args.output_dir)
            print(f"Exported YOLO dataset to {args.output_dir}.")
            return 0
    except (ManifestError, OSError, ValueError, json.JSONDecodeError) as exc:
        parser.exit(2, f"error: {exc}\n")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
