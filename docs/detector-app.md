# Local BCRS Vision console

The scanner uses one multi-container workflow for both one item and a table of
items. Run it locally with the container, mark and optional public-data shape
checkpoints:

```bash
PYTHONPATH=src .venv/bin/python -m bcrs_vision.detector_app --device mps --port 8768
```

Open <http://127.0.0.1:8768/>. On other hardware choose an available device.
The container, mark and shape models come from
[the runtime manifest](../configs/runtime-models.json) (`container`, `bcrs_mark`,
`bottle_shape_experimental`); their paths are printed at startup. Override any of them with
`--weights`, `--mark-weights` or `--condition-weights`.
Container boxes are shown from 30% confidence (`--display-confidence`, default 0.30);
weaker proposals still guide the search but are not drawn. See
[the retrain note](experiments/catalog-negatives-retrain-2026-10-27.md) for why.
These three checkpoints and the YuNet asset are included in
Git; [the runtime manifest](../configs/runtime-models.json) records their hashes.
Downloaded datasets and other training runs remain local. Face rejection
uses the bundled OpenCV Zoo YuNet model; it removes face-centred container
proposals rather than adding a face class to the bottle model.

To inspect the interface without loading trained models, run
`PYTHONPATH=src .venv/bin/python scripts/run_detector_ui_only.py --port 8768`.
This uses the same multi-container console but deliberately returns no container
boxes. It is an interface test, not a model validation run.

## Workflow

- Choose a **Camera** source or leave automatic selection, which prefers a named
  built-in laptop camera. **Connect camera** requests a landscape stream and starts scanning.
  The active device, actual dimensions and orientation appear below the feed. **Pause live scan** freezes observations;
  **Resume live scan** continues. There is no individual/bulk selector.
- Each confirmed item receives an ID and colour. Only outlines appear over the
  image; its matching colour, thumbnail, type, score and five checks are in the
  register beside the feed. Compact displays stack the register below it.
- Live tracks need two associated detections. A track leaving view becomes dim
  and is removed after three seconds. IDs are never reused in the page session,
  except that a removed item with a confirmed barcode is remembered for 30
  seconds: if a container that appeared after it left confirms the same barcode,
  it takes back the old ID, colour, barcode evidence and batch record. Two
  identical products swapped within that window are therefore treated as one.
  **Clear items** discards all current evidence. A fresh image or camera
  connection also starts fresh tracks.
- **Capture a still** pauses scanning, captures the available native camera
  pixels, and assesses each item found in that image. Existing matching tracks
  retain their evidence while the fresh crop is assessed. Capture results do
  not expire while viewing the still. Resume explicitly when ready. The still's
  items are saved to the batch.
- **Open photos** accepts one or several images. Each starts a fresh image scan,
  assesses each detected item, and saves the items to the batch, one photo after
  another.
- **Batch** (tab beside **In view**) collects saved items across photos and
  stills. Live items join only through **Add n items to batch**; adding the same
  live item again updates its record rather than counting it twice. A summary
  bar counts items that look fine, need a look or are still being checked, with
  the average damage when measured; the counts filter the list. **Compact**
  shrinks live cards to one row of check icons.
- **Damage** at the top of each card shows the condition model's
  `damage_percent` (0–100) or `damage` (0–1) when present. Under 15% is light
  wear, 15–39% some damage, 40% or more heavy damage, which marks the item as
  needing a look. Without a measured figure, the same slot shows the
  crushed-shape confidence (below) in neutral colours. The crushed/intact
  probability is never shown or exported as damage.
- **Verdict** on each card is *Accepted* only when a barcode is read and the
  BCRS mark is seen next to it. The barcode does not need to be in the product
  list. When it is listed, a camera type that contradicts the listing gives
  *Rejected*, and a volume outside 150 ml to 3 L gives *try again*. Damage or a
  crushed shape alone does not block acceptance; it only matters when it stops
  the barcode or mark being read.
- **Export scan** downloads a version-2 JSON report with separate per-item
  barcode reads, product records, mark and shape observations, damage and
  checklist states, plus a `batch` block (summary and saved items). The report
  never declares emptiness or RVM acceptance verified.
- The moon-bottle switch in the top bar toggles light and dark themes. Until it
  is used, the scanner follows the system setting.

The checklist distinguishes locating bars from decoding digits. Live codes
need two independent reads; a still needs one. Volume is checked only when the
actual decoded code matches the local catalogue and its recorded volume is
150–3000 ml. Finding a barcode-shaped region does not tick either row.
A mark score of at least 0.75 ticks the mark observation; lower candidates
remain pending. The shape check is explicitly experimental and only runs for a
trusted class whose model is loaded (plastic bottles, and cans when the can
model is present). It reads "Looks intact" or "Crushed or flattened. Check by
hand"; only uncertain results show the score. It does not assess holes or
hidden liquid.

## Processing and evidence isolation

### Detection resolution and diagnostics

Bulk full-frame inference defaults to 960 pixels (October 2026). On the
16-image labelled validation split of `container-drive-v2-negatives`, with the
deployed `drive-v2-negatives-seed3002` checkpoint on CPU (3 repeats, IoU >= 0.5):

| Mode | Size | Correct | Missed | Extra | Exact images | Median ms |
|---|---|---|---|---|---|---|
| still | 960 | 15/16 | 1 | 12 | 4 | 2070 |
| still | 1280 | 12/16 | 4 | 17 | 1 | 2107 |
| live-step | 960 | 15/16 | 1 | 3 | 13 | 117 |
| live-step | 1280 | 10/16 | 6 | 8 | 6 | 139 |

The checkpoint was trained at 640, and the 960 full-frame stage alone matched
all 16 items (2 extras) against 14 at 1280 (11 extras). The one 960 miss in this
table was a bottle-versus-can class swap at merging, fixed below. Each validation image holds one
item, so crowded scenes are untested; the test split was not used. The earlier
1280 default came from a user-observed live comparison, not a measurement.

All 12 still-mode extras above came from cropped searches: weaker boxes
wrapping a found item plus background (5), a bottle's base seen by a crop that
cuts it and boxed as a separate item, often as a can (4), a cap (1), a weak
background box (1) and the class swap (1). Three merge/crop rules now address
the enclosing boxes, the cut bases and the swap:

- Bulk merging drops a weaker box that contains at least 80% of a stronger one
  and is clearly wider across the narrow side. It previously also required 3x
  the area and aligned centres; crop views wrap items off-centre at 1.3-1.8x.
- In the full still sweep, a discovery-crop box within 3% of the crop side of
  an interior cut edge is treated as cut off (previously 4 px). Overlapping views
  and the whole-image turns see that item whole. Live requests run one view, so
  they keep 4 px: that view may be the only one holding a sideways bottle's length.
- When a longer box replaces one that looks cut short, it keeps the longer
  outline. If the two disagree on class, the label and score come from the
  full-frame box, else from the stronger one. In the swap, the full frame called
  the bottle a bottle but stopped short of its base; a rotated whole-image view
  outlined it fully as a can, and replacement copied the can label. The full
  frame is preferred because crops can see only a base and score it higher.
  Same-class replacements are unchanged.

A cap boxed inside its bottle is kept, because a wide box inside a tall one may
be a separate item lying across it. Same split, 960, after the changes:

| Mode | Correct (before -> after) | Extra | Exact images |
|---|---|---|---|
| still | 15/16 -> 16/16 | 12 -> 2 | 4 -> 14 |
| live-step | 15/16 -> 16/16 | 3 -> 0 | 13 -> 16 |

Because these rules were chosen by looking at that split, they were also checked
on 60 seeded-random training images (56 items, mostly Kaggle): no item was lost
in either mode, still extras fell 15 -> 5, and live-step was unchanged (3). That
sample had no class swaps, so the label rule is supported by one validation item.
Enable diagnostics with:

```powershell
.\.venv\Scripts\python.exe -m bcrs_vision.detector_app --device cpu --diagnostics
```

`--bulk-imgsz` accepts 640, 960 and 1280. It changes only the full-frame bulk
pass; cropped searches remain at their existing sizes. The 0.30 minimum bulk
display threshold is unchanged. Use `--bulk-imgsz 1280` to restore the
previous behaviour.

With `--diagnostics`, expand **Scan details** to see candidate counts through
full-frame output, mapped search candidates, face filtering, refinement, merging,
and display filtering. **Export scan** includes the last detection response's
per-stage boxes, scores, thresholds and resolution. It is a frame snapshot,
not a tracking history. These are post-model proposals, not raw network logits.
Search candidates have already passed crop-edge checks, and refinement can add
boxes, so counts need not decrease at every stage. Diagnostics are off by default
and add no inference calls. Single-item full-frame inference remains at 640.

For a repeatable comparison on existing photos:

```powershell
.\.venv\Scripts\python.exe scripts/compare_detection_resolution.py data/interim/pilot50 --sizes 960 1280 --mode still --repeats 3
```

Restore existing images first; empty directories fail explicitly before loading
the model. The script warms each configuration and writes a JSON report to
`runs/detect/resolution-comparison.json`. It preserves original still pixels.
For an existing YOLO validation split, pass its image and label directories:

```powershell
.\.venv\Scripts\python.exe scripts/compare_detection_resolution.py data/processed/container-drive-v2-negatives/images/val --labels data/processed/container-drive-v2-negatives/labels/val --sizes 960 1280
```

Labels must mirror image paths; negatives require explicit empty label files.
Labelled reports include same-class IoU >= 0.5 matches, misses, extras, precision,
recall, exact-scene counts and matches at each stage. Unlabelled reports show
boxes and timing only; more boxes do not prove better detection. Use development
or validation images for selection and preserve the final test set.
`--mode live-step` caps uploads at 1920 pixels, uses JPEG quality 94, and measures
the bulk fast path with search view 0. It does not measure a complete live
discovery cycle, browser latency, tracking, or barcode/mark workers. The tool
does not automatically select a resolution or modify runtime configuration.

### Scan guidance

Guidance also appears directly below the camera/photo, with the item's matching
ID and colour. Only actionable hints appear there when available, and unchanged
messages do not repeatedly update the live region. Per-item card hints remain
available in the register.

Each in-view card shows one corrective hint, in priority order: keep a clipped
container fully in view, move a very small container closer, steady/refocus a
blurred crop, turn an unread barcode toward the camera, or show an unresolved
Deposit Mark. Small means a native source box below 48 pixels on its short side
or 96 on its long side; this is a conservative capture hint, not a distance estimate.
Blur uses the existing Laplacian-variance threshold of 20, measured on the native
item crop in the barcode request. No extra requests or model passes are added.

Live detail hints require two completed inspections and 800 ms of persistence;
stills use one inspection and show feedback immediately. Queued/failed requests
do not count as unsuccessful reads. Detail hints expire after 2.5 seconds or a
substantial box change, and resolved/absent hints clear immediately. Guidance
does not modify evidence or verdicts. Overlap and glare diagnosis remain outside
this first version; empty scenes receive general placement guidance.

The camera requests up to 3840×2160, 16:9, 30 fps; these are preferences,
not permission to stretch or rotate the actual pixels. The browser/hardware
may supply different dimensions, which are displayed. Explicit device selection
avoids an unwanted browser-default camera. Captures keep the native orientation.

Container frames are capped at 1920 pixels on the longest edge. Frequent live
box updates use a full-frame 960 model pass with face rejection plus one 640
search view. Discovery includes quarter turns of the full image and overlapping
shallow landscape strips, plus overlapping tall and wide crops for table-sized
samples. A 16:9 image has 48 search views. Tall and rotated wide crops are
interleaved, with central wide views first so sideways discovery does not wait
behind an upright-only sweep. Live scanning reserves two discovery slots for
each eligible recovery slot. Discovery visits every view once per cycle,
ranking regions with less coverage by current containers first. Repeated
orientations of a region still receive separate visits. Recovery prioritises
recently missing items, then the least recently focused small/rotated item,
with a 350 ms cooldown per item. It rechecks the successful search context or
the item's native crop; stills inspect every view. This spreads recovery work across frames rather than
periodically blocking all boxes with a complete sweep. A crop hint selects pixels
and cannot create a model detection. Native barcode/mark crops remain separate.
Missing fast-frame observations hold their last measured outline for at most
500 ms, then only the three-second absent card remains. No synthetic frame-rate
interpolation occurs.

Crop-edge fragments are rejected. Bulk merging requires matching axis orientation
and comparable narrow-axis width. IoU overlap alone cannot discard offset
neighbours: narrow-axis centres must align, unless IoU is at least 0.85.
Fragments require at least 80 percent containment and aligned centres. A weak,
oversized enclosing proposal can still be discarded in favour of its stronger
individual box. Browser deduplication uses source pixel aspect ratio and the
same orientation/alignment guards; geometry cannot establish physical identity.
When two such proposals represent a complete item and one end of it, keep the
credible containing outline even if the end has a slightly higher score. This
requires matching orientation and comparable narrow-axis width; a scene-wide
proposal must not replace a narrow individual bottle.
Low proposals below 0.30 are not displayed. Angled views are recovered from
located bars when one initial candidate needs it; rotated outlines are mapped
from actual rotated inference, not cosmetically rotated axis-aligned guesses.

A separate single detail worker fairly schedules the least recently inspected
visible track. It sends that item's original-resolution crop to independent
barcode, mark and eligible shape endpoints. Each network request has a 12-second
timeout. It does not enqueue an unbounded backlog or block the container loop.
Weak marks are revisited after 600 ms and strong marks after 1200 ms; shape crops
after two seconds. Fair scheduling retries unresolved barcode reads after 250 ms
and accepted codes after 1000 ms. These intervals are minimum waits, not promises
of completion when multiple items share the worker. Barcode decoding uses ZXing/OpenCV,
including localized crop/rotation retries;
it never reads digits from the known-product catalogue as a shortcut. For
distant items (crop under 1000 px on its long side), when nothing reads and no
bars can be located, the whole crop is enlarged 2× then 3× (bicubic) and read
again; boxes map back to crop pixels. This adds up to about 0.4 s to a failed
read of a small crop; larger crops already hold a readable barcode and skip it. The mark model, when no mark scores at least 0.75 after
the sideways retries (which now run at the same 1280 px input size), also looks
at two overlapping halves of the crop (0–60% and 40–100% of its long side), so
a small mark reaches the model about 1.7× larger. Both retries only run after
the normal read fails, so close items cost nothing extra.

Dim light: a denoising filter before container detection was tried and
removed (October 2026). It helped on 1280 px test photos with added grain, but
live frames are 1920 px, where a dim room's grain reads lower and the filter
did not switch on; forced on, it did not reduce dim-light false boxes. Those
false boxes (a bright curtain rail, a face cut off by the frame edge) appear
only in zoomed search views and are handled by retraining with dim-light
negative frames.

Coordinates are normalized to the camera source. Detail crop coordinates map
back to that source. Codes and marks outside the item's box are rejected even
when a padded crop includes a neighbour. Results have item, reset-generation,
request-version and motion checks; late or removed-item responses cannot update
a replacement track. Type uses recent score-weighted votes and a decoded known
product rather than flipping on one contrary class prediction.

Barcode-only responses preserve a recent mark outline. Each outline expires
independently after 1600 ms or a substantial container movement; a fresh mark
request with no matching box clears that outline. The checklist retains earlier
mark evidence, so a historical score is not a promise of a box in every frame.
Weak mark observations also receive quarter-turn retries. The 0.75 checklist
threshold is unchanged; a 61% observation can have an outline while remaining
pending. Only measured geometry is displayed.

Tracks associate geometry, not physical identity. Similar touching/crossing
containers or long occlusions can produce new IDs or incorrect associations.
Space items apart and keep them reasonably stationary during bulk scanning.
This is not a trained re-identification system. Small print still needs enough
original pixels, focus and contrast; interpolation cannot recover uncaptured
barcode bars. Label-facing placement and higher-resolution capture help.
The approach follows the principle of inspecting smaller image regions at useful
object scale ([Ultralytics sliced inference guidance](https://docs.ultralytics.com/guides/sahi-tiled-inference/));
SAHI is not a dependency of this implementation.

## Shape experiment

The scanner also auto-loads `runs/condition/psu-can-mobilenet-v1/best.pt` when
present locally, or the explicit `--can-condition-weights` path. This is a
separate Portland State can-shape experiment, not a replacement bottle model.
`/api/health` advertises `experimental_condition_classes`; the browser schedules
each detected item's crop only for its supported type. Mixed condition requests
are routed to the corresponding models with original indexes preserved.
When `runs/condition/shape-shared-v1/best.pt` exists (built by
`scripts/merge_condition_models.py`) and no shape weights are passed, the
scanner loads that single file instead: one shared backbone with a bottle head
and a can head, each keeping its own temperature and threshold, so a frame's
bottles and cans share one backbone pass.

Bottle and can cards show a **Crushed-shape confidence** meter using the model's
`probabilities.crushed`, rather than the probability of whichever class won.
For example, 95% confidence in non-crushed shape becomes a 5% crushed-shape
score. This is a model score, not a physical damage percentage or a calibrated
probability of damage in arbitrary webcam scenes. Middle/uncertain scores remain
visible with an uncertainty note; poor-quality crops, expired live results,
disabled checks and mismatched container types show no numeric score.
Internal categorical decisions and verdict thresholds are unchanged.

Missing can weights leave that check unavailable without preventing bottle
scanning. Batch summaries show the saved per-item score; scan/batch exports add
`crushed_shape_confidence_percent` separately from the physical `damage` field,
which is never derived from class confidence. Model/type evidence remains in
`container_shape`; the legacy `bottle_shape` export field is empty for cans.
The shape check is always on whenever a shape model is loaded; there is no
toggle or bottle-only photo test in the page. Can assessment requires
a detected, sufficiently detailed can crop and cannot recover a missed detector
proposal. See [the can experiment](experiments/psu-can-condition.md) for source,
results and limitations. Can weights and source images are local, ignored data;
a fresh clone requires preparing/training the experiment or an authorised copy.

The shape classifier is MobileNetV3 Small trained solely on public WaRP-C
plastic-bottle crops. Its labels describe unflattened versus crushed/flattened
shape. Validation, training details and limits are in
[the public-data experiment](experiments/condition-public-2026-10-08.md).
Scores below 0.80 or unsuitable crops return unclear; a live observation expires
if it cannot be refreshed for three seconds. A captured-still observation
persists until a new assessment.
Wide bottle crops are turned 90 degrees once before shape classification to
match an upright view. This is deterministic, not a search for the highest score.

No human-assisted screening form is present. Empty contents behind an opaque
wrapper cannot be confirmed by this RGB camera. Damage predictions are not an
official scheme rejection rule, and the RVM makes the acceptance decision.

## Validation of the console update (8 October)

Automated checks cover five independent tracks, reordered/moved detections,
per-item codes and catalogue products, neighbouring evidence rejection, three
second expiry, reset/late-response safety, native crop mapping, fair detail
scheduling, label-free overlays and captured-still condition retention.

Real-model replay uses saved screenshots and a synthetic layout made from five
existing bottle photos; neither is a five-bottle live-camera acceptance test.
The face-only replay has no displayed container. Angled hand/bottle recovery
retains a real bottle proposal. The composite currently misses its crushed
bottle; remaining small-object detection and tiny-barcode decoding are model/
capture limitations, not solved by the UI. No screenshots were used for training
in this update. The other saved container checkpoints were compared and not
selected because they regressed these cases.

## Camera and update regression (2026-10-08)

The previous app received 1080×1920 from the browser; after explicit landscape
constraints, the current MacBook Air Camera supplied 1920×1080. Live empty-scene
updates measured roughly 18.5 Hz versus 7.5 Hz before. This is not a guaranteed
rate for five objects or while the GPU is busy with mark/condition inference.
A previous 1280-pixel five-photo fixture measured a warm median HTTP round trip
of 29.0 ms for the frequent path versus 118.6 ms before. That earlier frequent
path found fewer small items. It has now been replaced by progressive search,
as described above. No retraining or confidence inflation is involved.

## Horizontal and small-sample regression (2026-10-08)

Four supplied camera regions were replayed through the actual local MPS models.
The horizontal and smallest examples originally returned zero containers; the
updated still path returns one bottle in each of the four examples. The browser
replay of the horizontal image decodes EAN-13 9336243003951, looks up 425 ml,
outlines the mark at 61%, and reports intact shape at 89%. It shows **4/5**,
because the mark remains below the unchanged 75% threshold. The smallest image
now shows a bottle at 52%, localized barcode bars and intact shape at 93%, but
barcode digits and the mark remain unresolved (**2/5**).

At a 1920-pixel upload edge, progressive HTTP replay measured median round trips
of 45.85 ms for the horizontal example and 42.35 ms for the small example.
Repeating their successful search contexts preserved actual detections. These
are isolated replay request timings, not measured five-item live-camera rates.
The existing five-photo composite now returns five bottle boxes; the face-only
replay returns none. An old annotated microphone screenshot produced a false
proposal around its embedded UI label. It is not a clean camera negative and
does not establish microphone-scene accuracy. The update does not solve every
background false positive or small-print detection case.

102 Python and 45 JavaScript regression tests pass. Browser verification used
the final local server and the supplied horizontal/small images. Screenshots
are resampled evidence rather than native camera frames, and were not used for
training. Five physical table samples still require a live acceptance test.

### Additional sideways regression

A subsequent 1412×796 camera-region screenshot still returned zero containers.
The model's full rotated views scored too low and the tall crops cut across the
bottle's length. Face rejection was not the cause. Native wide crops recover a
plastic-bottle proposal at 38.5% in the still replay; the browser shows one
container, a mark outline at 80%, and located barcode bars with unread digits.
Type remains uncertain and shape is not assessed because the container class
score is below its type-voting threshold. Thresholds were not lowered.

Six repeats of the successful live search context each returned one proposal;
the five warm HTTP requests had a 38.9 ms median. This excludes cold model
startup, the detail worker, full search-cycle time and physical camera latency.
The larger discovery sweep increases still-analysis cost and full search-cycle
time; individual live updates still request only one extra crop. The earlier
complete horizontal outline, small bottle, face-only negative and five-photo
fixture were replayed again. 105 Python and 45 JavaScript tests pass after adding
horizontal coverage and complete-versus-fragment regression checks.
The composite returns five proposals, but one spans multiple samples; count
alone does not establish correct five-item localization. This pre-existing
composite failure remains, alongside the small-print and background limitations.
