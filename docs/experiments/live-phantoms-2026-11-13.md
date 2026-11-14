# Live-session phantom items (2026-11-13)

Follows `deployed-rescore-2026-11-13.md`, whose live sweep found 27 / 207 empty frames boxed by two or more calls (an upper bound: box overlap between calls was not checked). Models as on `main`: `mix25negreal-s-seed3003` for `container`.

## Method

1. `scripts/record_live_sweep.py` runs every live call a session makes on a static frame (1280 px, JPEG 0.85, `mode=live&batch=1&search=k` for every discovery view k) and writes every displayed box with its source view, class, confidence and truth overlap. Frames: the 207 empty holdout frames plus `real_single` / `real_multi` (157 labelled items). Output: `runs/detect/phantom-2026-11-13/sweep.jsonl` (gitignored).
2. `scripts/analyse_live_phantoms.py` replays those calls through a simplified copy of `container-tracks.js` (start floor, IoU ≥ .15 matching with area ratio .35–2.85, expiry after `window` calls, confirmation after `hits` hits) and scores candidate rules. Not modelled: focus/recovery slots, same-container merging, real camera motion. `window` 6 ≈ hosted CPU reply gap, 20 ≈ local GPU.

## Where empty-frame boxes come from

| Source | Boxes | Confidence ≥ 0.5 |
|---|---|---|
| Discovery view (zoomed crop) | 131 | 71 |
| Full frame | 48 | 48 |

All 48 full-frame boxes are one frame (`clip6-empty-hands-1/f0150.jpg`): a washed-out person with raised hands, boxed as `plastic_bottle` 0.54 on every call. The face filter did not remove it.

## Rules (static replay)

| Rule | Empty frames showing a phantom (of 207) | Labelled items confirmed (of 157) | Phantom items on labelled photos |
|---|---|---|---|
| **Current**: 2 hits, start ≥ 0.3, any view | 7 (window 6) / 11 (window 20) | 135 / 136 | 19 / 22 |
| Discovery-view boxes count only at ≥ 0.7 | **1** | 135 | 11 |
| 3 hits | **1** | 135 | 11 / 13 |
| Track needs ≥ 1 full-frame hit | 1 | 132 | 8 |

Full grid: `runs/detect/phantom-2026-11-13/rules.json`.

## Reading

- Phantoms come mainly from low-confidence boxes in zoomed discovery views that recur at the same spot. Requiring discovery-view boxes to reach 0.7 removes 6–10 of 7–11 phantom frames and halves phantoms on labelled photos, with no loss of confirmed items on this set. It does not slow confirmation.
- Three hits does about the same but adds one reply of delay before any item shows (noticeable on the hosted CPU Space).
- Requiring a full-frame hit costs 3–4 real items (small/distant ones found only by zooming).
- The last phantom is a full-frame model error on a person and repeats every call, so no tracking rule removes it. It needs hard negatives (people, raised hands, washed-out exposure) or a face-filter fix.
- One seed, static frames, small empty set (4 clips). Confirm with a real live session before relying on the numbers.

## Change (2026-11-14)

`container-tracks.js` now drops live boxes that carry a `search_view` (discovery-view boxes) below `DISCOVERY_MIN_CONFIDENCE = 0.7` before tracking, so they neither start, extend nor confirm a track. Full-frame boxes keep the 0.3 start floor, and still scans are unaffected. Test: `tests/test_container_tracks.js`, "live discovery-view boxes below 0.7 …".

The replay excluded all non-full-frame boxes below 0.7. The app filters only `search_view` boxes, so focus-recovery boxes without a view index are still kept. These were absent from the recorded sweep, so the replay figures apply.

Not yet confirmed in a real camera session. The remaining person-as-bottle phantom needs model or face-filter work.
