"""Freeze and score the container-condition (shape) holdout.

    python scripts/evaluate_condition_holdout.py freeze
    python scripts/evaluate_condition_holdout.py evaluate --weights runs/condition/warp-mobilenet-v1/best.pt

`freeze` collects human-checked team photos that carry a `deformation`
attribute (intact / light / severe), de-duplicated by file SHA-256, grouped by
physical container. It refuses to overwrite an existing holdout file.

`evaluate` runs every crop through ConditionPreview.predict (same size/blur
guards, sideways rotation and 0.80 abstention as the scanner) on CPU, for:
  * the original WaRP test crops (harness check against the documented matrix)
  * the frozen team holdout (real phone photos, human boxes)
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"
HOLDOUT = DATA / "annotations/condition-holdout-2026-11-14.jsonl"
WARP_MANIFEST = DATA / "external/condition-public/warp/manifest.json"
SOURCES = ["container-drive-v1.jsonl", "drive-2026-10-26-queue.jsonl",
           "c04-next-draft.jsonl", "logo-closeups-queue.jsonl"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def team_objects():
    """Yield flat records (one per object) from reviewed team annotation files."""
    for name in SOURCES:
        for line in (DATA / "annotations" / name).open(encoding="utf-8"):
            r = json.loads(line)
            if "objects" in r:  # pilot schema: image with objects
                for o in r["objects"]:
                    yield name, r, o, o.get("container_id")
            elif r.get("status") == "checked" and r.get("box_origin") == "human_checked":
                yield name, r, r, r.get("container_id") or f"{r.get('collector_id')}:{r.get('group')}"


def freeze():
    if HOLDOUT.exists():
        raise SystemExit(f"{HOLDOUT} already exists; the holdout is frozen")
    seen, rows = set(), []
    for source, image, obj, container in team_objects():
        level = (obj.get("attributes") or {}).get("deformation")
        if level is None:
            continue
        path = DATA / image["image_path"]
        if not path.is_file():
            print("missing", path)
            continue
        digest = sha256(path)
        key = (digest, tuple(round(v) for v in obj["bbox_xyxy"]))
        if key in seen:
            continue
        seen.add(key)
        rows.append({"image_id": image["image_id"], "path": image["image_path"], "sha256": digest,
                     "width": image["width"], "height": image["height"],
                     "class_name": obj["class_name"], "bbox_xyxy": obj["bbox_xyxy"],
                     "deformation": level, "group": container, "source": source})
    HOLDOUT.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    counts = collections.Counter((r["class_name"], r["deformation"]) for r in rows)
    groups = collections.Counter((r["class_name"], r["deformation"]) for r in {(r["group"], r["class_name"], r["deformation"]): r for r in rows}.values())
    print(f"froze {len(rows)} objects -> {HOLDOUT}\nobjects {dict(counts)}\ncontainers {dict(groups)}")


def evaluate(weights: Path, out: Path):
    from PIL import Image, ImageDraw, ImageOps
    from bcrs_vision.condition_preview import ConditionPreview
    model = ConditionPreview(weights)
    result = {"weights": str(weights.relative_to(REPO)).replace("\\", "/"), "threshold": model.threshold,
              "temperature": model.temperature}

    # 1. WaRP original test crops: whole image is the crop.
    matrix = collections.Counter()
    for rec in json.loads(WARP_MANIFEST.read_text())["records"]:
        if rec["source_split"] != "test":
            continue
        obs = model.predict((REPO / rec["path"]).read_bytes(), [[0, 0, 1, 1]], ["plastic_bottle"])["observations"][0]
        matrix[(rec["label"], obs.get("predicted_class", "guard"), obs["label"] != "unclear")] += 1
    result["warp_test"] = {f"{t}->{p}{'' if a else ' (abstain)'}": n for (t, p, a), n in sorted(matrix.items())}

    # 2. Frozen team holdout.
    rows, crops = [], []
    for line in HOLDOUT.open(encoding="utf-8"):
        r = json.loads(line)
        path = DATA / r["path"]
        assert sha256(path) == r["sha256"], f"holdout file changed: {path}"
        with Image.open(path) as raw:
            # Boxes are in EXIF-upright coordinates; the scanner also receives upright frames.
            im = ImageOps.exif_transpose(raw).convert("RGB")
            assert im.size == (r["width"], r["height"]), f"orientation/size mismatch {path} {im.size}"
            buffer = io.BytesIO()
            im.save(buffer, "JPEG", quality=95)
            data = buffer.getvalue()
            x0, y0, x1, y1 = r["bbox_xyxy"]
            region = [max(0, x0 / im.width), max(0, y0 / im.height), min(1, x1 / im.width), min(1, y1 / im.height)]
            crop = im.convert("RGB").crop((round(x0), round(y0), round(x1), round(y1)))
        obs = (model.predict(data, [region], [r["class_name"]])["observations"][0]
               if r["class_name"] == model.container_class else
               {"label": "unclear", "reason": "no condition model for this class"})
        rows.append({**r, "label": obs["label"], "predicted_class": obs.get("predicted_class"),
                     "p_crushed": (obs.get("probabilities") or {}).get("crushed"), "reason": obs.get("reason", "")})
        crops.append(crop)
    result["team"] = rows
    summary = collections.Counter((r["class_name"], r["deformation"], r["label"]) for r in rows)
    result["team_summary"] = {" / ".join(k): n for k, n in sorted(summary.items())}

    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    # Contact sheet of bottle crops, damaged first, with prediction text.
    order = sorted((i for i, r in enumerate(rows) if r["class_name"] == "plastic_bottle"),
                   key=lambda i: (rows[i]["deformation"] == "intact", rows[i]["deformation"]))
    tile, cols = 220, 8
    sheet = Image.new("RGB", (cols * tile, ((len(order) + cols - 1) // cols) * (tile + 30)), "white")
    draw = ImageDraw.Draw(sheet)
    for k, i in enumerate(order):
        r, crop = rows[i], crops[i].copy()
        crop.thumbnail((tile, tile))
        x, y = (k % cols) * tile, (k // cols) * (tile + 30)
        sheet.paste(crop, (x, y))
        p = "-" if r["p_crushed"] is None else f"{r['p_crushed']:.2f}"
        draw.text((x + 2, y + tile + 2), f"{r['group']} {r['deformation']}", fill="black")
        draw.text((x + 2, y + tile + 15), f"-> {r['label']} pC={p}", fill="red" if r["deformation"] != "intact" else "black")
    sheet.save(out / "team-bottles.jpg", quality=85)
    print(json.dumps({k: v for k, v in result.items() if k != "team"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze")
    ev = sub.add_parser("evaluate")
    ev.add_argument("--weights", type=Path, required=True)
    ev.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.cmd == "freeze":
        freeze()
    else:
        weights = args.weights.resolve()
        evaluate(weights, args.out or REPO / "runs/condition-eval" / weights.parent.name)
