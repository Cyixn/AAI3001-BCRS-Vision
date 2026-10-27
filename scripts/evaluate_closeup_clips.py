"""Score webcam check clips against the close-up pass condition (spec section 6).

Clips: data/check/webcam-closeup/<plastic_bottle|metal_can|other>__<name>.<ext>, about 10 s each,
held 5-7 cm from the webcam and slowly rotated. Run once per selected model; clips never tune it.
"""
import argparse
import json
from pathlib import Path

import cv2

from bcrs_vision.closeup_type import CloseupType, clip_result, parse_clip_name

VIDEO_SUFFIXES = {".mp4", ".mov", ".webm", ".mkv", ".avi"}


def clip_timeline(model: CloseupType, path: Path, rate: float) -> list[tuple[float, dict]]:
    """Sample frames at the scanner's analysis rate and classify each like the live scanner does."""
    video = cv2.VideoCapture(str(path))
    if not video.isOpened():
        raise ValueError(f"Cannot open {path}")
    timeline, next_t = [], 0.0
    try:
        while True:
            ok, frame = video.read()
            if not ok:
                break
            t = video.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if t + 1e-6 < next_t:
                continue
            next_t += 1 / rate
            _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 94])  # scanner sends JPEG 0.94
            timeline.append((t, model.predict(jpeg.tobytes())["probabilities"]))
    finally:
        video.release()
    return timeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clips", type=Path, default=Path("data/check/webcam-closeup"))
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--rate", type=float, default=7.0, help="Frames analysed per second (scanner is about 7)")
    parser.add_argument("--output", type=Path, help="Optional JSON report path")
    args = parser.parse_args()
    clips = sorted(p for p in args.clips.iterdir() if p.suffix.lower() in VIDEO_SUFFIXES)
    labelled = [(p, *parse_clip_name(p)) for p in clips]
    if not {c for _, c, _ in labelled} >= {"plastic_bottle", "metal_can"}:
        raise SystemExit("The check set needs at least one plastic_bottle and one metal_can clip")
    model = CloseupType(args.weights)
    rows = []
    for path, container, product in labelled:
        result = clip_result(clip_timeline(model, path, args.rate), container)
        rows.append({"clip": path.name, "class": container, "product": product, **result})
    print(f"{'clip':40} {'first >=80%':>11} {'peak':>6} {'wrong >=80%':>11}  result")
    for r in rows:
        first = "n/a" if r["class"] == "other" else "never" if r["time_to_correct_s"] is None else f"{r['time_to_correct_s']:.1f} s"
        print(f"{r['clip']:40} {first:>11} {r['peak_correct']:6.2f} {str(r['wrong_reached']):>11}  "
              f"{'PASS' if r['passed'] else 'FAIL'}")
    overall = all(r["passed"] for r in rows)
    print(f"Overall: {'PASS' if overall else 'FAIL'} ({sum(r['passed'] for r in rows)}/{len(rows)} clips)")
    if args.output:
        args.output.write_text(json.dumps({"weights": str(args.weights), "rate": args.rate, "passed": overall,
                                           "clips": rows}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
