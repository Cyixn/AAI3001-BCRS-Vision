"""Do artificial dents stop the scanner reading the BCRS mark or the barcode?

    python scripts/check_dent_readability.py --device 0

For each reviewed positive deposit-mark close-up (one image per physical
container, frozen condition holdout excluded) the scanner's own readers run on:
  original | dent over mark | dent over barcode | dent clear of both
Readers are the live configuration: MarkPreview (mark-v4, 1280, rotated and
split fallbacks) and detector_app._barcode_detail (ZXing + OpenCV locator).
Each is run at native resolution and at a webcam-like 1280 px long side.

Eligibility rule (user, 2026-11-14): not eligible if damage hinders EITHER the
mark OR the barcode. A source only counts when the original is fully readable.
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))
from synth_dents import DATA, HOLDOUT, SOURCES, dent  # noqa: E402

MARK_WEIGHTS = REPO / "runs/detect/deposit-mark-v4-1280-seed3001/weights/best.pt"


def iou(a, b):
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return inter / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def dent_at(image, centre, radius, rng):
    """Apply a dent inside a window around centre (full-resolution, pasted back)."""
    h, w = image.shape[:2]
    half = int(3.2 * radius * 2.5)
    x0, y0 = max(0, int(centre[0]) - half), max(0, int(centre[1]) - half)
    x1, y1 = min(w, int(centre[0]) + half), min(h, int(centre[1]) + half)
    out = image.copy()
    out[y0:y1, x0:x1] = dent(image[y0:y1, x0:x1], (centre[0] - x0, centre[1] - y0), radius, rng)
    return out


def read(image_bgr, scale, mark_model, barcode_detail):
    from PIL import Image
    img = image_bgr if scale == 1 else cv2.resize(image_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    buffer = io.BytesIO()
    pil.save(buffer, "JPEG", quality=92)
    marks = mark_model.predict(buffer.getvalue())["marks"]
    codes = barcode_detail(pil)["barcodes"]
    return ([[v / scale for v in m["bbox_xyxy"]] + [m["confidence"]] for m in marks],
            [(c["value"], [v / scale for v in c["bbox_xyxy"]]) for c in codes])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=3001)
    parser.add_argument("--out", type=Path, default=REPO / "runs/condition-dent-check")
    args = parser.parse_args()
    from bcrs_vision.mark_preview import MarkPreview
    from bcrs_vision.detector_app import _barcode_detail
    mark_model = MarkPreview(MARK_WEIGHTS, input_size=1280, rotated_fallback=True, split_fallback=True, device=args.device)
    rng = np.random.default_rng(args.seed)

    held = {json.loads(line)["sha256"] for line in HOLDOUT.open()}
    rows = [json.loads(line) for line in SOURCES.open(encoding="utf-8")]
    rows = [r for r in rows if r["status"] == "positive" and r["boxes_xyxy"] and r["source_sha256"] not in held]
    by_container = {}
    for r in rows:
        by_container.setdefault(r["physical_container_id"], r)

    records = []
    for n, cid in enumerate(sorted(by_container)):
        r = by_container[cid]
        image = cv2.imread(str(DATA / r["image_path"]))
        assert image.shape[:2] == (r["height"], r["width"]), r["image_path"]
        mark = r["boxes_xyxy"][0]
        radius = 0.55 * max(mark[2] - mark[0], mark[3] - mark[1])
        for res, scale in (("native", 1.0), ("1280px", 1280 / max(image.shape[:2]))):
            marks, codes = read(image, scale, mark_model, _barcode_detail)
            mark_ok = any(iou(m[:4], mark) > .3 for m in marks)
            bar = codes[0][1] if codes else None
            base = {"container": cid, "image_id": r["image_id"], "resolution": res}
            records.append({**base, "variant": "original", "mark_read": mark_ok, "barcode_read": bool(codes)})
            if not (mark_ok and codes):
                continue  # only sources fully readable before the dent tell us what the dent did
            value = codes[0][0]

            def centre(b):
                return ((b[0] + b[2]) / 2 + rng.normal(0, radius * .2), (b[1] + b[3]) / 2 + rng.normal(0, radius * .2))

            def clear(c, b):
                return not (b[0] - 1.5 * radius < c[0] < b[2] + 1.5 * radius and b[1] - 1.5 * radius < c[1] < b[3] + 1.5 * radius)

            variants = [("dent over mark", centre(mark), radius), ("dent over barcode", centre(bar), radius)]
            for _ in range(500):
                c = (rng.uniform(0, image.shape[1]), rng.uniform(0, image.shape[0]))
                if clear(c, mark) and clear(c, bar):
                    variants.append(("dent clear of both", c, 0.8 * radius))
                    break
            for name, c, rad in variants:
                dented = dent_at(image, c, rad, rng)
                d_marks, d_codes = read(dented, scale, mark_model, _barcode_detail)
                records.append({**base, "variant": name,
                                "mark_read": any(iou(m[:4], mark) > .3 for m in d_marks),
                                "barcode_read": any(v == value for v, _ in d_codes)})
                if res == "1280px" and n < 40:
                    args.out.mkdir(parents=True, exist_ok=True)
                    small = cv2.resize(dented, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                    cv2.imwrite(str(args.out / f"{cid}-{name.replace(' ', '-')}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"{n + 1}/{len(by_container)} {cid}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "records.jsonl").write_text("".join(json.dumps(x) + "\n" for x in records), encoding="utf-8")
    table = collections.defaultdict(collections.Counter)
    for x in records:
        t = table[(x["resolution"], x["variant"])]
        t["n"] += 1
        t["mark_read"] += x["mark_read"]
        t["barcode_read"] += x["barcode_read"]
        t["eligible_by_readers"] += x["mark_read"] and x["barcode_read"]
    summary = {f"{res} | {v}": dict(c) for (res, v), c in sorted(table.items())}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
