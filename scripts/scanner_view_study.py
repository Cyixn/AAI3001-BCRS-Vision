"""Which scanner view makes empty-frame false boxes, and does the box check fix them?

Runs the bulk still scanner once per image with diagnostics, keeps each image's displayed boxes and
the candidates they were merged from, then scores them with and without the box check. With --no-views it also
reruns without the 38 discovery views (full frame + native-crop refine only) to time and score that.

  python scripts/scanner_view_study.py --part val --box-type runs/box_type/box-type-v1/seed3001/best.pt
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from bcrs_vision import detector_app  # noqa: E402
from bcrs_vision.box_type import recheck_classes  # noqa: E402
from evaluate_detection_metrics import match_boxes, read_split  # noqa: E402

NAMES = ["plastic_bottle", "metal_can"]


def replay(rows: list[dict], *, check_threshold: float | None = None) -> dict:
    """Score saved scanner output, optionally after the box check."""
    totals = Counter(images=len(rows))
    for row in rows:
        displayed = row["displayed"]
        if check_threshold is not None and row["checks"] is not None:
            displayed = recheck_classes(displayed, row["checks"], check_threshold)
        truths = [(NAMES.index(name), box) for name, box in row["truths"]]
        preds = [(NAMES.index(d["class_name"]), d["confidence"], d["bbox_xyxy"]) for d in displayed]
        matched = match_boxes(truths, preds, conf=0.0)
        totals.update(truth=len(truths), correct=sum(matched["tp"]), extra=sum(matched["fp"]),
                      either_class=matched["either_class_tp"], images_with_box=bool(displayed))
    return {key: totals[key] for key in ("images", "truth", "correct", "either_class", "extra", "images_with_box")}


def collect(detector, rows, box_type=None) -> list[dict]:
    out = []
    for path, truths in rows:
        started = time.perf_counter()
        result = detector.predict(path.read_bytes(), bulk=True)
        seconds = time.perf_counter() - started
        stages = result["diagnostics"]["stages"]
        # The display floor is applied before any rule here; both filter box by box, so order does not matter.
        floor = result["diagnostics"]["display_confidence"]
        displayed = [d for d in stages["merged"] if d["confidence"] >= floor]
        checks = None
        if box_type is not None and displayed:
            from PIL import Image
            with Image.open(path) as image:
                checks = box_type.check(image.convert("RGB"), [d["bbox_xyxy"] for d in displayed])
        out.append({"image": path.name, "seconds": round(seconds, 3),
                    "truths": [(NAMES[c], box) for c, box in truths],
                    "displayed": displayed, "candidates": stages["refined"], "checks": checks})
    return out


def empty_view_report(rows: list[dict]) -> dict:
    """Which view made each displayed empty-frame box, and how many views agreed with it."""
    views, support = Counter(), Counter()
    for row in rows:
        for d in row["displayed"]:
            kind = detector_app._view_of(d)
            views[kind[0] if kind[0] != "search" else f"search view {kind[1]}"] += 1
            support[detector_app._view_support(d, row["candidates"])] += 1
    return {"boxes_by_view": dict(views.most_common()), "boxes_by_view_support": dict(sorted(support.items()))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights", type=Path, default=None, help="detector; default is the deployed one")
    parser.add_argument("--box-type", type=Path, help="per-box can/bottle check checkpoint")
    parser.add_argument("--check-threshold", type=float, default=0.5)
    parser.add_argument("--data", type=Path, default=REPO / "data/processed")
    parser.add_argument("--empty", type=Path, default=REPO / "data/interim/no-container-frames/holdout")
    parser.add_argument("--device", default="0")
    parser.add_argument("--part", default="val", choices=("val", "test"),
                        help="labelled split; compare rules on val, report on test")
    parser.add_argument("--no-views", action="store_true", help="also run without the discovery views")
    parser.add_argument("--output", type=Path, default=REPO / "runs/detect/scanner-view-study.json")
    args = parser.parse_args()

    names = {"real": "container-drive-v2-negatives", "multi": "container-multi-v1"}
    splits = {f"{name}_{args.part}": read_split(args.data / folder / "images" / args.part,
                                               args.data / folder / "labels" / args.part)
              for name, folder in names.items()}
    splits["empty"] = [row for folder in sorted(p for p in args.empty.iterdir() if p.is_dir())
                       for row in read_split(folder, None)]
    weights = args.weights or detector_app.manifest_weights("container")
    detector = detector_app.UltralyticsDetector(weights, device=args.device, diagnostics=True)
    box_type = None
    if args.box_type:
        from bcrs_vision.box_type import BoxType
        box_type = BoxType(args.box_type, threshold=args.check_threshold)

    modes = {"all views": detector_app._discovery_views}
    if args.no_views:
        modes["no discovery views"] = lambda width, height: []
    report = {"weights": str(weights), "box_type": str(args.box_type), "part": args.part, "modes": {}}
    original = detector_app._discovery_views
    try:
        for mode, views in modes.items():
            detector_app._discovery_views = views
            detector.predict(splits["empty"][0][0].read_bytes(), bulk=True)  # warm-up, not timed
            rows = {split: collect(detector, split_rows, box_type) for split, split_rows in splits.items()}
            entry = {"seconds_per_photo": {split: round(sum(r["seconds"] for r in rs) / len(rs), 3)
                                           for split, rs in rows.items()},
                     "empty_views": empty_view_report(rows["empty"]), "variants": {}}
            for check in ([None, args.check_threshold] if box_type else [None]):
                label = "box check" if check else "detector class"
                entry["variants"][label] = {split: replay(rs, check_threshold=check)
                                            for split, rs in rows.items()}
                print(mode, "|", label, json.dumps(entry["variants"][label]), flush=True)
            entry["rows"] = rows
            report["modes"][mode] = entry
    finally:
        detector_app._discovery_views = original
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("wrote", args.output)


if __name__ == "__main__":
    main()
