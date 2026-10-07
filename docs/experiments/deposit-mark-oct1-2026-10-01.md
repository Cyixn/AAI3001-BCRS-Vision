# Deposit Mark follow-up experiment, 2026-10-01

The team confirmed all 40 new review photos. The local queue contains 22
mark-positive photos with 23 boxes and 18 mark-negative photos. The review
page had no completion state and used to cycle back to the first record;
it now announces completion after the final save and on reload.

`src/bcrs_vision/data/mark_oct1.py` exported these confirmations together
with the previous C04 v2 dataset. Product groups, not individual photos, set
the split. Five new beer products (10 photos: five positive, five negative)
were reserved from training. The resulting dataset is local and Git-ignored
at `data/processed/deposit-mark-closeups-oct1-v3/`:

| Split | Photos | Positive photos | Mark boxes |
|---|---:|---:|---:|
| Train | 86 | 49 | 52 |
| Validation | 11 | 6 | 6 |
| Test | 27 | 14 | 14 |

The v3 mark-only model was initialized from the C04 v2 mark checkpoint,
trained at 960 pixels with seed 3001 and early stopping, and saved locally at
`runs/detect/deposit-mark-oct1-v3-960/weights/best.pt`. On the same combined
27-photo test set, the old model scored mAP50 **0.776** and the new model
**0.876**. Both checkpoints were also evaluated on only the ten new reserved
photos at confidence 0.25, counting a box correct at IoU at least 0.5:

| Model | Mark photos found | Correct boxes | Extra boxes | Missed boxes | False boxes on five negative photos |
|---|---:|---:|---:|---:|---:|
| Previous C04 v2 | 5/5 | 5 | 2 | 0 | 0 |
| October v3 | 4/5 | 4 | 0 | 1 | 0 |

The new model is cleaner at this threshold but misses the gold-on-white
Stella Artois mark in `20260928_181615.jpg`. Lowering the confidence threshold
to 0.20 did not recover it and introduced an extra box elsewhere. The
ten-photo holdout is small, and its boxes were reviewed after seeing
model-assisted proposals. It is held out from training but is not a blind,
independent test. The full test set mixes older and newly reviewed material.
These figures do not establish live-camera reliability.

For a camera trial, a separate local experimental preview is available at
<http://127.0.0.1:8771/>. It uses v3 at confidence 0.25 and draws purple
candidate mark boxes on camera frames or uploaded photos. It does not feed
the scanner checklist or eligibility decision. To restart it locally:

```sh
PYTHONPATH=src .venv/bin/python -m bcrs_vision.mark_preview \
  --weights runs/detect/deposit-mark-oct1-v3-960/weights/best.pt --port 8771
```

The main scanner can also load the same checkpoint with `--mark-weights` and
show a top purple candidate automatically. It now uses 1280-pixel model input;
the separate preview remains at 960 pixels. On the 2026-10-07 Rokeby camera
screenshot crop, 960 pixels showed no candidate at confidence 0.25, while
1280 pixels found the visible mark at 0.339 confidence. On the ten newer
reserved photos, this setting found 5/5 marks but added two extra boxes on
positive photos; neither setting put a box on the five negative photos.
These photos informed the input-size choice and are not a fresh independent
test. Purple candidates remain unverified. The current checklist tick reports
model detection only and does not establish refund eligibility.

After the sideways 7 October Rokeby camera failure, the main scanner tries
90- and 270-degree mark views only when the upright view has no candidate,
using a 960-pixel rotated pass and mapping the box back to camera coordinates.
The supplied sideways screenshot then returned a mark candidate at 0.809
confidence. On the same ten newer reserved photos used above, this fallback
left the count at 5/5 positive photos with a box and 0/5 negative photos with
a box. That small, already-inspected set is a regression check, not proof of
general live-camera accuracy; rotated fallback can be slower on no-mark frames.

The next evidence to collect is a small live trial of distinct physical
products, particularly small marks, gold or low-contrast print, and
recycling/halal/brand logos that resemble the mark. Save a frame whenever
the purple box misses a visible mark or highlights a different logo, then
review those frames before another training iteration. Do not activate the
mark criterion in the main scanner from this experiment alone.
