"""Merge user-checked product drafts into product_catalog.json.

Only drafts whose `decision` is `accept` or `fix` are added. Anything
incomplete, an unresolved type conflict, or a clash with an existing entry
stops the merge with the barcode named.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

FIELDS = ("barcode", "name", "volume_ml", "container_class", "verification", "evidence_images")
TYPES = {"plastic_bottle", "metal_can"}


def merge(drafts: list[dict], catalog: list[dict]) -> list[dict]:
    by_code = {r["barcode"]: r for r in catalog}
    for d in drafts:
        if d.get("decision") not in {"accept", "fix"}:
            continue
        code = d.get("barcode")
        entry = {"barcode": code, "name": d.get("name"), "volume_ml": d.get("volume_ml"),
                 "container_class": d.get("container_class"), "verification": "photo_checked",
                 "evidence_images": d.get("evidence_images")}
        if d.get("status") == "conflict" and not entry["container_class"]:
            raise ValueError(f"type conflict not resolved: {code}")
        if (not entry["name"] or type(entry["volume_ml"]) is not int or entry["volume_ml"] <= 0
                or entry["container_class"] not in TYPES or not entry["evidence_images"]):
            raise ValueError(f"draft is missing name, volume, type or evidence: {code}")
        if code in by_code and {k: by_code[code].get(k) for k in FIELDS if k != "evidence_images"} != \
                {k: entry[k] for k in FIELDS if k != "evidence_images"}:
            raise ValueError(f"barcode already in the catalog with different fields: {code}")
        by_code.setdefault(code, entry)
    return [by_code[c] for c in sorted(by_code)]


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drafts", type=Path, default=root / "data/annotations/catalog-drafts.jsonl")
    parser.add_argument("--catalog", type=Path, default=root / "src/bcrs_vision/product_catalog.json")
    args = parser.parse_args()
    drafts = [json.loads(line) for line in args.drafts.read_text(encoding="utf-8").splitlines() if line.strip()]
    catalog = json.loads(args.catalog.read_text(encoding="utf-8"))
    merged = merge(drafts, catalog)
    args.catalog.write_text(json.dumps(merged, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"catalog entries: {len(catalog)} -> {len(merged)}")


if __name__ == "__main__":
    main()
