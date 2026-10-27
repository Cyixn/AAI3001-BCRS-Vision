"""Index the manually downloaded Kaggle "Drinking Waste Classification" set (train-only).

Download it yourself from https://www.kaggle.com/datasets/arkadiyhacks/drinking-waste-classification
and unzip so that AluCan/ and PET/ sit somewhere under data/external/drinking-waste/.
"""
import argparse
import hashlib
import json
from pathlib import Path

SOURCE = "https://www.kaggle.com/datasets/arkadiyhacks/drinking-waste-classification"
LICENSE = "CC0: Public Domain"  # Kaggle dataset page, checked 2026-10-27
FOLDERS = {"AluCan": "metal_can", "PET": "plastic_bottle"}  # Glass and HDPEM are not used
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def index_drinking_waste(root: Path, license_name: str = LICENSE) -> dict:
    records = []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() in IMAGE_SUFFIXES and path.parent.name in FOLDERS:
            records.append({"path": str(path.resolve()), "label": FOLDERS[path.parent.name],
                            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "split": "train"})
    return {"source": SOURCE, "license": license_name, "records": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/external/drinking-waste"))
    args = parser.parse_args()
    manifest = index_drinking_waste(args.root)
    if not manifest["records"]:
        raise SystemExit(f"No AluCan/ or PET/ images found under {args.root}")
    (args.root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    counts = {label: sum(r["label"] == label for r in manifest["records"]) for label in FOLDERS.values()}
    print(counts)


if __name__ == "__main__":
    main()
