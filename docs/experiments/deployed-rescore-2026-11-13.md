# Re-score of the deployed scanner (2026-11-13)

Follows commit `a10fdda`, which made YOLO26s `mix25negreal-s-seed3003` both the `container` and `container_bulk` model. The earlier full-scanner figures ("0.96 one-item F1", "0 / 207 empty frames") were measured with the YOLO26n `drive-v2-negatives-seed3002` detector, which no longer ships.

Code: `scripts/evaluate_full_scanner.py` (new; replaces the scratch driver behind `full-scanner-check-2026-11-06.json`). Output (gitignored): `runs/detect/rescore-2026-11-13/deployed.json`.

```powershell
.venv\Scripts\python.exe scripts/evaluate_full_scanner.py --output runs/detect/rescore-2026-11-13/deployed.json
```

# What the UI actually calls

`detector.js` always sends `batch=1`, so the web UI uses two server paths:

| Path | Request | Server pipeline |
|---|---|---|
| **Still** | `/api/detect?batch=1` (opened photos, captured stills) | `container_bulk` (s3003), imgsz 960, discovery views off, native-crop recheck, 0.30 floor, no box check |
| **Live** | `/api/detect?mode=live&batch=1&search=k` (camera) | `container` (s3003), imgsz 960 full frame plus one discovery view per frame, 0.30 floor, no box check |
| Single | `/api/detect` | `container` + box check v3 s3002. **Not called by the current UI.** |

So box check v3 is loaded on the Space but never runs for visitors.

# Validation of the driver

Before scoring new paths, the driver reproduced rows from `full-scanner-check-2026-11-06.json`:

- `26s s3003 | bulk no views` (the still path): exact match, 0.892 / 0.719 / 5 empty.
- `deployed + v3 | single` (YOLO26n + check): exact match on real_single (0.963, 0 extra, 0 wrong) and empty frames (0). real_multi gave 0.267 against 0.329: same 2 extra boxes and 14 photos with a box, but 5 fewer correct. The old scratch driver ran before the check was wired into `predict` (`fa4449b`), so it probably applied the check slightly differently. This path does not ship.

# Results: deployed models, seed 3003 only (not a 3-seed median)

PyTorch on GPU, same as the earlier full-scanner table. Counts at IoU 0.5.

| Path | real_single F1 | real_single extra / wrong class | real_multi F1 | real_multi either-class recall | real_multi extra / wrong class | Empty frames boxed (of 207) |
|---|---|---|---|---|---|---|
| **Still** | 0.89 | 4 / 3 | **0.72** | 0.76 (87/115) | 24 / 9 | **5** |
| **Live, per frame** | 0.89 | 5 / 1 | 0.78 | 0.81 (93/115) | 16 / 9 | **3** |
| Single (unused) | 0.92 | 4 / 1 | 0.63 | 0.59 | 19 / 7 | 0 |
| *Previous still path: YOLO26n, bulk all views (UI photos before 2026-11-06)* | *0.92* | *4 / 0* | *0.51* | *0.37* | *6 / 2* | *24* |
| *YOLO26n + check v3, single (previous poster figure; not called by the UI since 2026-10-26)* | *0.96* | *0 / 0* | *0.33* | — | — | *0* |

Live-path caveats: each test photo is scored as one frame, resized to 1280 px at JPEG 0.85 as the client does, with discovery view `k` cycling by image index. There is no client-side tracking, so this is a per-frame proxy, not a measurement of a live session. The phone-camera frames themselves were not tested.

**Live session on empty frames (sweep).** A live session cycles through all 38 discovery views, so the 3 / 207 per-frame figure understates false items. Running every view on each empty frame:

- 100 of 207 frames get a box from at least one call.
- 27 of 207 frames get a box from 2 or more calls. `container-tracks.js` confirms a track after 2 hits, so this is an upper bound on frames that show a false item (box overlap between calls was not checked).

For comparison, this seed's still scan with all views boxed 83 of 207 (`full-scanner-check-2026-11-06.json`). **Expect occasional phantom items when the camera points at an empty scene during a live demo.**

**Space parity.** The 24 real_multi photos posted to the Space's `/api/detect?batch=1` (ONNX, CPU) returned 102 boxes in total, matching the local PyTorch still run (78 correct + 24 extra). Per-photo counts were not compared.

# What changes for the poster

1. **"0 / 207" no longer describes what ships.** The photo scan boxes 5 / 207, down from 24 / 207 for the previous photo scan. Live sessions are worse (sweep above). The only path with 0 / 207 is single mode, which the UI does not call.
2. **"0.51 → 0.72" still holds** for the deployed seed: 0.719 on the still path, against 0.506 for the previous photo scan.
3. **One-item photos: 0.92 → 0.89** from the previous shipped photo scan to the current one. The 0.96 figure came from single mode, which the UI has not called since 2026-10-26.
4. **"A single item gets the detector plus the class check" is not what the app does.** Every UI request is a batch request, so the check never runs. On these test sets the check path scores better on one-item photos (0.92, 0 / 207 empty) but worse on piles (0.63). Whether to route single items to it is a team decision, to be made on validation splits.
5. **Methodology and the pipeline diagram** (`docs/poster/diagrams/bcrs-pipeline.dot`) still show the box check as an active stage.

# Not changed

No model, seed, threshold or routing was changed on these test sets. If the team wants the check in use, the decision (for example, a single-item toggle in the UI) should be made on validation splits, not on these numbers.
