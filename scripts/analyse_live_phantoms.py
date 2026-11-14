"""Replay recorded live calls through a simplified copy of container-tracks.js.

Each frame is treated as a static camera view: its calls arrive in order k = 0..K-1 (one
full discovery cycle). Tracking follows container-tracks.js: an unmatched box at or above
the start floor opens a track, a box joins the best track at IoU >= .15 with an area ratio
in (.35, 2.85), a track expires after `window` calls without a hit, and a track is shown
once it has `hits` hits. Focus/recovery slots and same-container merging are not modelled.

Reports, per rule: empty frames that show a phantom item, labelled items that get a
confirmed track (IoU >= .5 with that truth on its confirming hits), and phantom items on
labelled photos.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from evaluate_detection_metrics import read_split  # noqa: E402


def iou(a, b):
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda x: max(0, x[2] - x[0]) * max(0, x[3] - x[1])  # noqa: E731
    return overlap / max(1e-9, area(a) + area(b) - overlap)


def replay(calls, truths, *, hits, window, start_floor, view_floor, need_full):
    """Return (confirmed phantom tracks, set of truth indices with a confirmed track)."""
    tracks, done = [], []
    for k, boxes in enumerate(calls):
        tracks = [t for t in tracks if k - t["last"] <= window] if k else tracks
        boxes = [b for b in boxes if b["view"][0] == "full" or b["confidence"] >= view_floor]
        pairs = []
        for ti, t in enumerate(tracks):
            for bi, b in enumerate(boxes):
                ratio = ((b["box"][2] - b["box"][0]) * (b["box"][3] - b["box"][1])) / max(
                    1e-9, (t["box"][2] - t["box"][0]) * (t["box"][3] - t["box"][1]))
                overlap = iou(t["box"], b["box"])
                if overlap >= .15 and .35 < ratio < 2.85:
                    pairs.append((overlap, ti, bi))
        used_t, used_b = set(), set()
        for _, ti, bi in sorted(pairs, reverse=True):
            if ti in used_t or bi in used_b:
                continue
            used_t.add(ti), used_b.add(bi)
            observe(tracks[ti], boxes[bi], k, truths)
        for bi, b in enumerate(boxes):
            if bi not in used_b and b["confidence"] >= start_floor:
                t = {"hits": 0, "box": b["box"], "last": k, "full": False, "truth_hits": defaultdict(int)}
                observe(t, b, k, truths)
                tracks.append(t)
        for t in tracks:
            if not t.get("confirmed") and t["hits"] >= hits and (t["full"] or not need_full):
                t["confirmed"] = True
                done.append(t)
    phantoms, found = 0, set()
    for t in done:
        best = max(t["truth_hits"].items(), key=lambda kv: kv[1], default=(None, 0))
        if best[0] is None or best[1] * 2 < t["hits"]:
            phantoms += 1
        else:
            found.add(best[0])
    return phantoms, found


def observe(t, b, k, truths):
    t["hits"] += 1
    t["box"], t["last"] = b["box"], k
    t["full"] = t["full"] or b["view"][0] == "full"
    for index, truth in enumerate(truths):
        if iou(b["box"], truth) >= .5:
            t["truth_hits"][index] += 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sweep", type=Path, required=True)
    parser.add_argument("--balanced", type=Path, default=ROOT / "data/processed/container-test-balanced-2026-11-06")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from PIL import Image

    # Empty-frame names repeat across clip folders, so a frame is a run of calls starting at 0.
    frames, frame_id = defaultdict(list), -1
    for line in args.sweep.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        frame_id += row["call"] == 0
        frames[(row["split"], row["image"], frame_id)].append((row["call"], row["boxes"]))
    truths = {}
    for split in ("real_single", "real_multi"):
        for path, boxes in read_split(args.balanced / "images" / split, args.balanced / "labels" / split):
            with Image.open(path) as image:
                w, h = image.size
            truths[(split, path.name)] = [[v / (w if i % 2 == 0 else h) for i, v in enumerate(b)] for _, b in boxes]

    # Where empty-frame boxes come from.
    sources = defaultdict(lambda: [0, 0])
    for (split, _, _), calls in frames.items():
        for _, boxes in calls:
            for b in boxes:
                key = (split == "empty", b["view"][0])
                sources[key][0] += 1
                sources[key][1] += b["confidence"] >= .5
    report = {"box_sources": {f"{'empty' if e else 'labelled'}/{v}": {"boxes": n, "conf>=.5": hi}
                              for (e, v), (n, hi) in sorted(sources.items())}, "rules": []}
    print(json.dumps(report["box_sources"], indent=1))

    n_items = sum(len(t) for t in truths.values())
    n_empty = sum(1 for s, _, _ in frames if s == "empty")
    grid = itertools.product([2, 3, 4], [6, 20], [.3, .5], [.3, .5, .7], [False, True])
    for hits, window, start_floor, view_floor, need_full in grid:
        if view_floor < start_floor:
            continue
        empty_shown = phantom_labelled = items = 0
        for key, calls in frames.items():
            calls = [boxes for _, boxes in sorted(calls, key=lambda call: call[0])]
            phantoms, found = replay(calls, truths.get(key[:2], []), hits=hits, window=window, start_floor=start_floor,
                                     view_floor=view_floor, need_full=need_full)
            if key[0] == "empty":
                empty_shown += phantoms > 0
            else:
                phantom_labelled += phantoms
                items += len(found)
        rule = {"hits": hits, "window_calls": window, "start_floor": start_floor, "view_floor": view_floor,
                "need_full_frame_hit": need_full, "empty_frames_with_phantom": empty_shown,
                "empty_frames": n_empty, "items_found": items, "items": n_items,
                "phantoms_on_labelled": phantom_labelled}
        report["rules"].append(rule)
    report["rules"].sort(key=lambda r: (r["empty_frames_with_phantom"], -r["items_found"]))
    args.output.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"{'hits':>4} {'win':>3} {'start':>5} {'view':>4} {'full':>5} | empty/{n_empty} items/{n_items} lab_phantoms")
    for r in report["rules"]:
        print(f"{r['hits']:>4} {r['window_calls']:>3} {r['start_floor']:>5} {r['view_floor']:>4} "
              f"{str(r['need_full_frame_hit']):>5} | {r['empty_frames_with_phantom']:>5} {r['items_found']:>9} "
              f"{r['phantoms_on_labelled']:>5}")


if __name__ == "__main__":
    main()
