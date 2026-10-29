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
  and is removed after three seconds. IDs are never reused in the page session.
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
  needing a look. The crushed/intact probability is never shown as damage.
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
remain pending. Bottle shape is explicitly experimental and only runs for a
trusted plastic-bottle class. It does not assess cans, holes or hidden liquid.

## Processing and evidence isolation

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
behind an upright-only sweep. Live frames alternate discovery with
rechecking the successful search context of a tracked small/rotated item; stills
inspect every view. This spreads recovery work across frames rather than
periodically blocking all boxes with a complete sweep. A crop hint selects pixels
and cannot create a model detection. Native barcode/mark crops remain separate.
Missing fast-frame observations hold their last measured outline for at most
500 ms, then only the three-second absent card remains. No synthetic frame-rate
interpolation occurs.

Crop-edge fragments are rejected. Merging uses IoU plus at least 80 percent
coverage of the smaller box and aligned narrow-axis centres, preventing a bottle's
partial top view from generating a second item while preserving adjacent objects.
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
it never reads digits from the known-product catalogue as a shortcut.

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

The shape classifier is MobileNetV3 Small trained solely on public WaRP-C
plastic-bottle crops. Its labels describe unflattened versus crushed/flattened
shape. Validation, training details and limits are in
[the public-data experiment](experiments/condition-public-2026-10-08.md).
Scores below 0.80 or unsuitable crops return unclear; a live observation expires
if it cannot be refreshed for three seconds. A captured-still observation
persists until a new assessment. **Test a cropped bottle photo** invokes only
this experiment and never ticks the container/barcode/volume/mark checks.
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
