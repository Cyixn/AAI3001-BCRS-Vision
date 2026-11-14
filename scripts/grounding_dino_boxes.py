"""Run Grounding DINO over a folder of photos and write raw boxes to JSONL (resumable)."""
import argparse
import json
from pathlib import Path

from bcrs_vision.grounding_labels import PROMPT, GroundingDino, upright

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--images-root", type=Path, default=Path("data"))
    parser.add_argument("--model", default="IDEA-Research/grounding-dino-base")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--box-threshold", type=float, default=0.35)
    parser.add_argument("--text-threshold", type=float, default=0.25)
    parser.add_argument("--prompt", default=PROMPT)
    args = parser.parse_args()
    root = args.images_root.resolve()
    done = set()
    if args.output.exists():
        done = {json.loads(line)["path"] for line in args.output.read_text(encoding="utf-8").splitlines() if line}
    paths = [p for p in sorted(args.folder.resolve().rglob("*")) if p.suffix.lower() in IMAGE_SUFFIXES]
    detector = GroundingDino(args.model, args.device, args.box_threshold, args.text_threshold)
    single = 0
    with args.output.open("a", encoding="utf-8") as out:
        for index, path in enumerate(paths, 1):
            key = path.relative_to(root).as_posix()
            if key in done:
                continue
            image = upright(path)
            boxes = detector.detect(image, args.prompt)
            single += len(boxes) == 1
            out.write(json.dumps({"path": key, "width": image.width, "height": image.height, "boxes": boxes}) + "\n")
            if index % 100 == 0:
                out.flush()
                print(f"{index}/{len(paths)}", flush=True)
    print(f"images {len(paths)}; newly processed with exactly one box: {single}")


if __name__ == "__main__":
    main()
