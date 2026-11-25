# Scanner console validation — 8 October 2026

Moved from the [scanner guide](../detector-app.md) on 2026-11-25. These are the
regression checks recorded when the multi-container console was rebuilt. The
models and some behaviour have changed since; the guide describes the current
scanner.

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
