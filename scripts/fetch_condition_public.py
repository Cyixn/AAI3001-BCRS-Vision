"""Fetch only public WaRP-C bottle crops, with pinned provenance and hashes.

WaRP's -full label means air-filled/not flat, not guaranteed undamaged.
Kaggle publisher metadata declares CC0. No user or team images are used.
"""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import random
from urllib.parse import quote
from urllib.request import urlopen

ROOT = Path("data/external/condition-public/warp")
COMMIT = "4f5f8cf6d3154d9ae0cde0c7c6333d307a12740b"
BASES = {"bottle-blue", "bottle-blue5l", "bottle-dark", "bottle-green",
         "bottle-milk", "bottle-oil", "bottle-transp"}


def read(url):
    with urlopen(url, timeout=60) as response:
        return response.read()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cap", type=int, default=250, help="Training crops per category; 0 keeps all")
    parser.add_argument("--manifest", type=Path, default=ROOT / "manifest.json")
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    tree = json.loads(read(f"https://api.github.com/repos/AIRI-Institute/WaRP/git/trees/{COMMIT}?recursive=1"))
    groups = {}
    for item in tree["tree"]:
        parts = item["path"].split("/")
        if item["type"] != "blob" or len(parts) != 5 or parts[:1] != ["Warp-C"] or parts[2] != "bottle":
            continue
        base = parts[3].removesuffix("-full")
        if base not in BASES or not parts[4].lower().endswith((".jpg", ".png")):
            continue
        groups.setdefault((parts[1], parts[3]), []).append(item["path"])
    paths = []
    rng = random.Random(3001)
    for (split, category), candidates in sorted(groups.items()):
        rng.shuffle(candidates)
        paths.extend(candidates[:args.cap or None] if split == "train_crops" else candidates)

    def fetch(path):
        target = ROOT / path
        target.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/AIRI-Institute/WaRP/{COMMIT}/{quote(path)}"
        if not target.exists():
            for attempt in range(3):
                try:
                    target.write_bytes(read(url))
                    break
                except Exception:
                    if attempt == 2:
                        raise
        category = path.split("/")[3]
        return {"path": str(target), "source_path": path, "url": url,
                "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                "category": category, "label": "intact" if category.endswith("-full") else "crushed",
                "source_split": "test" if "/test_crops/" in path else "train",
                "capture_group": Path(path).stem.rsplit("_", 1)[0]}

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        records = list(pool.map(fetch, paths))
    license_url = "https://www.kaggle.com/api/v1/datasets/list?search=warp-waste-recycling-plant-dataset"
    metadata = json.loads(read(license_url))
    publisher = next(x for x in metadata if x["ref"] == "parohod/warp-waste-recycling-plant-dataset")
    if publisher["licenseName"] != "CC0: Public Domain":
        raise RuntimeError("Dataset license changed; review before training")
    (ROOT / "publisher-metadata.json").write_text(json.dumps(publisher, indent=2))
    (ROOT / "README.md").write_bytes(read(f"https://raw.githubusercontent.com/AIRI-Institute/WaRP/{COMMIT}/README.md"))
    args.manifest.write_text(json.dumps({"source": "https://github.com/AIRI-Institute/WaRP",
        "commit": COMMIT, "license": publisher["licenseName"], "license_metadata_url": license_url,
        "seed": 3001, "train_cap_per_original_category": args.cap or None, "records": records}, indent=2))
    print(f"Downloaded {len(records)} public bottle crops", flush=True)


if __name__ == "__main__":
    main()
