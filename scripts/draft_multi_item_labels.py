"""Export Grounding DINO drafts for the real multi-item photos as a YOLO dataset to review.

Input: the JSONL written by grounding_dino_boxes.py. Output: upright JPEGs (EXIF applied)
and draft labels, Train photos to train/ and Test photos to test/, plus review.json listing
boxes whose class is a guess. Drafts are not ground truth: correct every image in a YOLO
labelling tool before any training or scoring.
"""
import argparse
import json
from pathlib import Path

from bcrs_vision.grounding_labels import draft_yolo_lines, upright


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("drafts", type=Path)
    parser.add_argument("--images-root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("data/annotations/multi-item-2026-11-05-draft"))
    args = parser.parse_args()
    review = {}
    for line in args.drafts.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        source = Path(row["path"])
        split = "test" if "Test" in source.parts else "train"
        # Train photos repeat names across scene folders' shots, so keep the folder in the name.
        name = source.stem if split == "test" else f"{source.parent.name}-{source.stem}"
        lines, unsure = draft_yolo_lines(row["boxes"], row["width"], row["height"])
        for kind in ("images", "labels"):
            (args.output / kind / split).mkdir(parents=True, exist_ok=True)
        upright(args.images_root / source).save(args.output / "images" / split / f"{name}.jpg", quality=95)
        (args.output / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        review[f"{split}/{name}"] = {"source": row["path"], "boxes": len(lines), "class_guessed_lines": unsure}
    (args.output / "classes.txt").write_text("plastic_bottle\nmetal_can\n", encoding="utf-8")
    (args.output / "dataset.yaml").write_text(
        f"path: {args.output.resolve().as_posix()}\ntrain: images/train\nval: images/test\ntest: images/test\n"
        "names:\n  0: plastic_bottle\n  1: metal_can\n", encoding="utf-8")
    (args.output / "review.json").write_text(json.dumps(
        {"status": "unreviewed Grounding DINO drafts; correct every box and class before use",
         "images": review}, indent=2), encoding="utf-8")
    print(f"{len(review)} images, {sum(r['boxes'] for r in review.values())} draft boxes, "
          f"{sum(len(r['class_guessed_lines']) for r in review.values())} with a guessed class -> {args.output}")


if __name__ == "__main__":
    main()
