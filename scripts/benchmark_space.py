"""Measure end-to-end scanner latency on the hosted Hugging Face Space.

Sends requests the way the browser does: photos resized to a 2560 px long edge
at JPEG quality 0.90 (``/api/detect?batch=1``), and live frames at 1280 px and
quality 0.85 with the barcode, mark and shape checks sent at the same time.
Times include the network round trip, which is reported separately.
Run it on the Space being compared, close together in time.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import statistics
import time

PHOTO_EDGE, PHOTO_QUALITY = 2560, 90
LIVE_EDGE, LIVE_QUALITY = 1280, 85


def spread(paths: list[Path], count: int) -> list[Path]:
    """``count`` paths taken evenly across the sorted list."""
    paths = sorted(paths)
    if count >= len(paths):
        return paths
    return [paths[i * len(paths) // count] for i in range(count)]


def browser_jpeg(image, edge: int, quality: int) -> bytes:
    """Resize like the page's frameCanvas (never upscale) and encode as JPEG."""
    from PIL import ImageOps
    image = ImageOps.exif_transpose(image).convert("RGB")
    image.thumbnail((edge, edge))
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=quality)
    return buffer.getvalue()


def summary(seconds: list[float]) -> dict:
    ordered = sorted(seconds)
    return {"n": len(ordered), "median": round(statistics.median(ordered), 2),
            "p90": round(ordered[max(0, int(0.9 * len(ordered)) - 1)], 2), "max": round(ordered[-1], 2)}


def video_frames(clip: Path, count: int):
    import cv2
    from PIL import Image
    video = cv2.VideoCapture(str(clip))
    total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    try:
        for k in range(count):
            video.set(cv2.CAP_PROP_POS_FRAMES, k * total // count)
            ok, frame = video.read()
            if ok:
                yield Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        video.release()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", type=Path, help="Folder of phone photos; each subfolder is reported as its own group")
    parser.add_argument("--space", default="DamonKri/bcrs-vision")
    parser.add_argument("--per-group", type=int, default=8, help="Photos sampled from each top-level subfolder")
    parser.add_argument("--live-clip", type=Path, help="Webcam clip for the live test; skipped when omitted")
    parser.add_argument("--live-frames", type=int, default=12)
    parser.add_argument("--live-class", default="metal_can", help="Container class sent with the shape check")
    parser.add_argument("--output", type=Path, help="Write every timing to this JSON file")
    args = parser.parse_args(argv)

    import httpx
    from PIL import Image
    from huggingface_hub import HfApi, get_token

    info = HfApi().space_info(args.space)
    base = f"https://{args.space.replace('/', '-').replace('_', '-').lower()}.hf.space"
    client = httpx.Client(headers={"Authorization": f"Bearer {get_token()}"}, timeout=300)

    def post(path: str, body: bytes) -> tuple[float, dict]:
        start = time.perf_counter()
        response = client.post(base + path, content=body, headers={"Content-Type": "image/jpeg"})
        response.raise_for_status()
        return time.perf_counter() - start, response.json()

    start = time.perf_counter()
    client.get(base + "/api/health").raise_for_status()
    wake = time.perf_counter() - start
    round_trips = []
    for _ in range(5):
        start = time.perf_counter()
        client.get(base + "/api/health")
        round_trips.append(time.perf_counter() - start)
    report = {"space": args.space, "space_commit": info.sha, "wake_seconds": round(wake, 1),
              "round_trip": summary(round_trips), "photos": {}, "live": {}}
    print(f"Space {args.space} at {info.sha[:8]}; first request {wake:.1f} s; "
          f"round trip median {report['round_trip']['median']:.2f} s")

    groups = {}
    for folder in sorted(p for p in args.photos.iterdir() if p.is_dir()):
        chosen = spread([p for p in folder.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}], args.per_group)
        if chosen:
            groups[folder.name] = chosen
    warm = next(iter(groups.values()))[0]
    with Image.open(warm) as image:
        post("/api/detect?batch=1", browser_jpeg(image, PHOTO_EDGE, PHOTO_QUALITY))
    rows = []
    for group, paths in groups.items():
        for path in paths:
            with Image.open(path) as image:
                seconds, result = post("/api/detect?batch=1", browser_jpeg(image, PHOTO_EDGE, PHOTO_QUALITY))
            rows.append({"group": group, "file": path.name, "seconds": round(seconds, 3),
                         "containers": len(result["detections"])})
        timings = [r["seconds"] for r in rows if r["group"] == group]
        found = [r["containers"] for r in rows if r["group"] == group]
        report["photos"][group] = {**summary(timings), "containers_median": statistics.median(found),
                                   "containers_max": max(found)}
        print(f"photo {group:12s} {report['photos'][group]}")
    report["photos"]["all"] = summary([r["seconds"] for r in rows])
    print(f"photo {'all':12s} {report['photos']['all']}")

    if args.live_clip:
        condition = (f"/api/condition?regions={json.dumps([[0, 0, 1, 1]])}"
                     f"&classes={json.dumps([args.live_class])}")
        paths = ["/api/detect?mode=live&batch=1", "/api/barcode", "/api/mark-preview", condition]
        names = [p.split("?")[0] for p in paths]
        per_call = {name: [] for name in names}
        whole = []
        with ThreadPoolExecutor(len(paths)) as pool:
            for frame in video_frames(args.live_clip, args.live_frames):
                body = browser_jpeg(frame, LIVE_EDGE, LIVE_QUALITY)
                start = time.perf_counter()
                for name, (seconds, _) in zip(names, pool.map(lambda p: post(p, body), paths)):
                    per_call[name].append(seconds)
                whole.append(time.perf_counter() - start)
        report["live"] = {name: summary(t) for name, t in per_call.items()} | {"whole_frame": summary(whole)}
        for name, value in report["live"].items():
            print(f"live  {name:20s} {value}")
    if args.output:
        args.output.write_text(json.dumps({**report, "photo_rows": rows}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
