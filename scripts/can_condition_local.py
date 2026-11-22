"""Add the team's own can photos and webcam frames to the PSU can-shape experiment.

    python scripts/can_condition_local.py crops --device 0
    python scripts/can_condition_local.py manifest --heldout coke qoo --out data/interim/can-condition-local/manifest-no-coke.json
    python scripts/can_condition_local.py evaluate --weights runs/condition/<run>/best.pt

crops     Container crops made as the live app makes them: the app's own detector
          (live request, face filter included), top box whatever its class, padded
          7% x / 4% y (detector.js itemCrop). The condition model receives the whole crop.
manifest  The audited PSU manifest plus local crops. Local crops of the --heldout
          groups get split "heldout" (never trained on); light damage is never trained on.
evaluate  Scores every local crop and the frozen holdout's metal cans through
          ConditionPreview.predict (size/blur guards, rotation, 0.80 threshold).

Groups are physical cans (pokka, coke) or intact-can clips (bandung, fnn, qoo), so a
held-out group is an unseen can, not an unseen frame.
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
OUT = REPO / "data/interim/can-condition-local"
PSU = REPO / "data/external/condition-public/psu/manifest.json"
HOLDOUT = REPO / "data/annotations/condition-holdout-2026-11-14.jsonl"
CONTAINER_WEIGHTS = REPO / "runs/detect/mix25negreal-s-seed3003/weights/best.pt"
DAMAGED = REPO / "data/raw/damaged-2026-11-14"
INTACT_CLIPS = REPO / "data/raw/single-item-2026-11-06/Video"

# Draft labels (data/annotations/damaged-set-2026-11-14-draft.jsonl), shape only.
# "light" = dented but shape mostly kept; reported, never trained on.
PHONE = {**{n: ("pokka", "intact") for n in (2, 6, 10, 11)},
         **{n: ("pokka", "light") for n in (1, 3, 5)},
         **{n: ("pokka", "crushed") for n in (4, 7, 8, 9)},
         13: ("coke", "light"),
         **{n: ("coke", "crushed") for n in (12, 14, 15, 16, 17, 18, 19, 20)}}
VIDEOS = [  # path, first frame, last frame, group, label
    (DAMAGED / "webcam/WIN_20261114_16_36_58_Pro.mp4", 0, 949, "pokka", "crushed"),
    (DAMAGED / "webcam/WIN_20261114_16_37_47_Pro.mp4", 0, 1100, "coke", "light"),
    (DAMAGED / "webcam/WIN_20261114_16_37_47_Pro.mp4", 1150, 1367, "pokka", "crushed"),
    *[(INTACT_CLIPS / f"metal_can__{name}__1.mp4", 0, 10**6, name, "intact") for name in ("bandung", "fnn", "qoo")],
]


def crops(device: str, step: int, cap: int):
    import cv2
    from bcrs_vision.detector_app import UltralyticsDetector
    model = UltralyticsDetector(CONTAINER_WEIGHTS, device=device)
    (OUT / "crops").mkdir(parents=True, exist_ok=True)
    records, missed = [], collections.Counter()

    def add(image, name, group, label, source, frame):
        h, w = image.shape[:2]
        # The live request (mode=live): fast + bulk, which includes the face filter.
        found = model.predict(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes(),
                              fast=True, bulk=True)["detections"]
        if not found:
            missed[(group, label)] += 1
            return
        top = max(found, key=lambda d: d["confidence"])
        x0, y0, x1, y1 = top["bbox_xyxy"]
        px, py = .07 * (x1 - x0), .04 * (y1 - y0)
        box = [max(0, int(x0 - px)), max(0, int(y0 - py)), min(w, int(x1 + px)), min(h, int(y1 + py))]
        path = OUT / "crops" / f"{name}.png"
        cv2.imwrite(str(path), image[box[1]:box[3], box[0]:box[2]])
        records.append({"path": path.relative_to(REPO).as_posix(), "label": label, "capture_group": f"local-{group}",
                        "group": group, "source": source, "frame": frame, "box": box,
                        "detected_class": top["class_name"], "detected_conf": round(top["confidence"], 3)})

    for n, (group, label) in PHONE.items():
        add(cv2.imread(str(DAMAGED / f"phone/{n}.jpg")), f"phone-{n}", group, label, f"phone/{n}.jpg", None)
    for path, first, last, group, label in VIDEOS:
        cap_ = cv2.VideoCapture(str(path))
        total = min(last, int(cap_.get(cv2.CAP_PROP_FRAME_COUNT)) - 1)
        stride = max(step, (total - first + 1) // cap)  # at most `cap` frames per segment
        for i in range(first, total + 1, stride):
            cap_.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, frame = cap_.read()
            if ok:
                add(frame, f"{path.stem}-{i:05d}", group, label, path.name, i)
    (OUT / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    table = collections.Counter((r["group"], r["label"], r["detected_class"]) for r in records)
    print(json.dumps({"crops": {" / ".join(k): v for k, v in sorted(table.items())},
                      "undetected": {" / ".join(k): v for k, v in sorted(missed.items())}}, indent=2))


def manifest(heldout: list[str], out: Path):
    psu = json.loads(PSU.read_text(encoding="utf-8"))
    local = [json.loads(line) for line in (OUT / "records.jsonl").open(encoding="utf-8")]
    unknown = set(heldout) - {r["group"] for r in local}
    if unknown:
        raise ValueError(f"Unknown held-out groups: {sorted(unknown)}")
    for r in local:
        r["split"] = "heldout" if r["group"] in heldout else "excluded" if r["label"] == "light" else "train"
    records = psu["records"] + [r for r in local if r["split"] == "train"]
    data = {**{k: psu[k] for k in ("container_class", "label_mapping")},
            "source": f"{psu['source']} + team can photos and webcam frames (data/raw/damaged-2026-11-14, single-item-2026-11-06)",
            "license": psu["license"] + "; team images are private project data",
            "public_only": False, "psu_manifest_sha256": __import__("hashlib").sha256(PSU.read_bytes()).hexdigest(),
            "heldout_groups": heldout,
            "split_counts": {s: dict(collections.Counter(r["label"] for r in records if r["split"] == s))
                             for s in ("train", "validation", "test")},
            "local_counts": {s: dict(collections.Counter(f"{r['group']}/{r['label']}" for r in local if r["split"] == s))
                             for s in ("train", "heldout", "excluded")},
            "limitations": psu["limitations"] + " Local data: two damaged cans and three intact-can clips; frames of one clip are correlated.",
            "records": records}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(json.dumps({k: data[k] for k in ("split_counts", "local_counts")}, indent=2))


def evaluate(weights: Path, out: Path | None):
    from PIL import Image, ImageOps
    from bcrs_vision.condition_preview import ConditionPreview
    model = ConditionPreview(weights, container_class="metal_can")

    def score(data: bytes, region):
        obs = model.predict(data, [region], ["metal_can"])["observations"][0]
        return obs["label"] if obs.get("predicted_class") else "guard", (obs.get("probabilities") or {}).get("crushed")

    rows = []
    for r in map(json.loads, (OUT / "records.jsonl").open(encoding="utf-8")):
        label, p = score((REPO / r["path"]).read_bytes(), [0, 0, 1, 1])
        rows.append({"set": "local", "group": r["group"], "truth": r["label"], "source": r["source"],
                     "detected_class": r["detected_class"], "pred": label, "p_crushed": p})
    for r in map(json.loads, HOLDOUT.open(encoding="utf-8")):
        if r["class_name"] != "metal_can":
            continue
        with Image.open(REPO / "data" / r["path"]) as raw:
            im = ImageOps.exif_transpose(raw).convert("RGB")
        buffer = io.BytesIO()
        im.save(buffer, "JPEG", quality=95)
        x0, y0, x1, y1 = r["bbox_xyxy"]
        label, p = score(buffer.getvalue(), [max(0, x0 / im.width), max(0, y0 / im.height), min(1, x1 / im.width), min(1, y1 / im.height)])
        rows.append({"set": "holdout", "group": r["group"], "truth": r["deformation"], "source": r["path"],
                     "detected_class": "human box", "pred": label, "p_crushed": p})
    summary = collections.defaultdict(collections.Counter)
    for r in rows:
        key = f"{r['set']} {r['group']} {r['truth']}" if r["set"] == "local" else f"holdout cans {r['truth']}"
        summary[key][r["pred"]] += 1
    out = out or REPO / "runs/condition-eval" / f"{weights.parent.name}-cans"
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps({"weights": str(weights), "summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    for key, counts in sorted(summary.items()):
        print(f"{key:28s} " + "  ".join(f"{k} {counts[k]}" for k in ("intact", "crushed", "unclear", "guard")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("crops")
    c.add_argument("--device", default="cpu")
    c.add_argument("--step", type=int, default=6)
    c.add_argument("--cap", type=int, default=60, help="most frames per video segment")
    m = sub.add_parser("manifest")
    m.add_argument("--heldout", nargs="*", default=[])
    m.add_argument("--out", type=Path, required=True)
    e = sub.add_parser("evaluate")
    e.add_argument("--weights", type=Path, required=True)
    e.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.cmd == "crops":
        crops(args.device, args.step, args.cap)
    elif args.cmd == "manifest":
        manifest(args.heldout, args.out)
    else:
        evaluate(args.weights, args.out)
