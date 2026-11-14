"""Draft a hand- and face-box review queue over the container training set (for bcrs_vision.multi_box_workbench).

Each queued photo keeps its existing bottle/can boxes (classes 0/1) and gets Grounding DINO
"hand." drafts as class 2 and "face." drafts (--faces) as class 3, flagged as guesses. Drafts
covering over 35% of the photo, or overlapping a labelled container at IoU > 0.4, are dropped as
Grounding DINO noise; so is a hand draft overlapping a face draft at IoU > 0.5.

A photo is queued when it has any raw hand or face box (hand score >= 0.25, face score >= 0.5 and not KAGGLE; at most 35% of the photo)
or comes from a hand-held source (LOGO, DRIVE, C0x pilot). Repeated copies (REALMULTI-r1/r2) are queued once
as r0. Photos are saved upright without metadata, so normalized boxes match what YOLO trains on.
`not_queued.txt` lists the rest for a spot check.

  python scripts/draft_hand_labels.py data/interim/hand-grounding-dino-2026-11-14.jsonl       --faces data/interim/face-grounding-dino-2026-11-14.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402

sys.path.insert(0, str(ROOT / "src"))

from bcrs_vision.grounding_labels import iou, upright  # noqa: E402

HAND_HELD = ("LOGO", "DRIVE", "C01-", "C02-", "C03-", "C04-", "C05-")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("proposals", type=Path)
    parser.add_argument("--base", type=Path, default=ROOT / "data/processed/container-multi-v1-mix25-neg-real")
    parser.add_argument("--output", type=Path, default=ROOT / "data/annotations/hand-2026-11-14-draft")
    parser.add_argument("--faces", type=Path, help="Grounding DINO 'face.' proposals (same photos)")
    parser.add_argument("--also", type=Path, help="file names to queue regardless of drafts (one per line)")
    args = parser.parse_args()
    also = set(args.also.read_text(encoding="utf-8").split()) if args.also else set()
    if args.output.exists():
        raise FileExistsError(args.output)
    data_root = ROOT / "data"

    def read(path: Path | None) -> dict:
        rows = {}
        for line in (path.read_text(encoding="utf-8").splitlines() if path else []):
            row = json.loads(line)
            rows[(data_root / row["path"]).resolve()] = row
        return rows

    proposals, face_proposals = read(args.proposals), read(args.faces)

    review, skipped = {}, []
    for image in sorted(p for p in (args.base / "images").rglob("*") if p.is_file()):
        split = image.parent.name
        if image.name.startswith(("REALMULTI-r1-", "REALMULTI-r2-")):
            continue
        row = proposals[image.resolve()]
        w, h = row["width"], row["height"]

        def small(boxes: list[dict], min_score: float) -> list[list[float]]:
            return [b["bbox_xyxy"] for b in boxes if b["score"] >= min_score and
                    (b["bbox_xyxy"][2] - b["bbox_xyxy"][0]) * (b["bbox_xyxy"][3] - b["bbox_xyxy"][1]) <= .35 * w * h]

        raw = small(row["boxes"], 0.25)
        # Spot check: face drafts below 0.5 were mostly the deposit logo or bottle labels, and
        # KAGGLE floor photos had no real faces at any score.
        raw_faces = (small(face_proposals[image.resolve()]["boxes"], 0.5)
                     if args.faces and not image.name.startswith("KAGGLE") else [])
        if not raw and not raw_faces and not image.name.startswith(HAND_HELD) and image.name not in also:
            skipped.append(f"{split}/{image.name}")
            continue
        container_lines = [l for l in (args.base / "labels" / split / f"{image.stem}.txt").read_text().splitlines()
                           if l.strip()]
        containers = []
        for l in container_lines:
            _, cx, cy, bw, bh = map(float, l.split())
            containers.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
        faces = [b for b in raw_faces if all(iou(b, c) <= .4 for c in containers)]
        hands = [b for b in raw if all(iou(b, c) <= .4 for c in containers) and all(iou(b, f) <= .5 for f in faces)]
        draft_lines = [f"{cls} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"
                      for cls, drafts in ((2, hands), (3, faces)) for x1, y1, x2, y2 in drafts]
        queue_split = "test" if split == "test" else "train"
        (args.output / "images" / queue_split).mkdir(parents=True, exist_ok=True)
        (args.output / "labels" / queue_split).mkdir(parents=True, exist_ok=True)
        picture = upright(image)
        if picture.size != (w, h):
            raise ValueError(f"size differs from proposals: {image}")
        picture.save(args.output / "images" / queue_split / f"{image.stem}.jpg", "JPEG", quality=92)
        (args.output / "labels" / queue_split / f"{image.stem}.txt").write_text(
            "".join(l + "\n" for l in container_lines + draft_lines), encoding="utf-8")
        first_draft = len(container_lines) + 1
        review[f"{queue_split}/{image.stem}"] = {
            "class_guessed_lines": list(range(first_draft, first_draft + len(draft_lines))),
            "source_split": split, "source_name": image.name}
    (args.output / "review.json").write_text(json.dumps({"images": review}, indent=1), encoding="utf-8")
    (args.output / "not_queued.txt").write_text("".join(s + "\n" for s in skipped), encoding="utf-8")
    print(f"queued {len(review)} photos ({sum(bool(v['class_guessed_lines']) for v in review.values())} with hand/face drafts); "
          f"not queued {len(skipped)}")


if __name__ == "__main__":
    main()
