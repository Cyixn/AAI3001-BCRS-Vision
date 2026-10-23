# Local detector application

The detector application accepts a JPEG, PNG, or WebP upload, can capture a
still frame, and can continuously inspect frames from the hosting laptop's
camera. It runs the trained detector on the computer hosting the server and
overlays container boxes in the browser.

## Start the app

Install the training extra and provide a trained checkpoint:

From a fresh source checkout, first download the pinned, MIT-licensed
[OpenCV Zoo YuNet model](https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx)
used to suppress face-shaped false bottle boxes:

```sh
python scripts/fetch_yunet.py
```

The script verifies a fixed SHA-256 before saving the ignored model file.
Project-trained detector weights remain separate local artifacts.

```powershell
$env:YOLO_CONFIG_DIR = (Resolve-Path ".yolo-config").Path
bcrs-detect-app `
  --weights runs/detect/pilot50-yolo26n-seed3001/weights/best.pt `
  --port 8768
```

To also test the provisional BCRS mark checkpoint in the same camera view,
start with `--mark-weights runs/detect/deposit-mark-oct1-v3-960/weights/best.pt`.
The **Show BCRS mark boxes** switch is under **Mark model details** and is
on by default when a mark checkpoint is loaded. In the one-container view, at most one candidate appears
as a round cream outline, with its status shown in Scan results. During live scanning the
mark preview checks each available live frame in the background at
1280-pixel model input, with one mark request in flight at a time. Bottle and
barcode updates do not wait for mark inference. All three overlays now draw
on the same live refresh, but mark boxes are still based on separate model
inference and may lag a rapidly moving container. Small box-position changes
are smoothed in the display; raw model confidence and saved evidence are not.
The fourth checklist row reports whether the mark model has detected a mark.
The cream outline remains on the camera view. This is a detection check, not
verification of a refund or an official eligibility decision.

Open <http://127.0.0.1:8768>. Choose an existing photograph, or select **Use
camera** and then **Start live scan**. Hold up one beverage container and rotate
it slowly. The current detector box updates while the inspection checklist
accumulates evidence from usable frames.

An uploaded photograph is assessed as **one image**. It can establish that a
container was detected in that image or that a barcode was decoded, but it
cannot satisfy a live-session stable-frame count or demonstrate multiple views.
Those counters appear only during camera inspection.

The application listens on loopback only. Images are sent to the local Python
process for inference and are not retained by the server. Accepted uploads are
limited to 20 MB and 50 megapixels.

### Test the interface without trained weights

```powershell
.venv\Scripts\python.exe scripts\run_detector_ui_only.py --port 8768
```

This serves the real page, barcode reader, frame-quality check and product
catalog, but replaces the container model with one that returns no boxes, so
the container check stays waiting. Use it for interface and webcam testing only.

## Interface

The scanner uses the bcrs.sg colour palette; the colour tokens are at the top
of `detector.css`. The results panel opens with a neutral summary, "N of M camera checks passed",
and a bar with one segment per check. It never states eligibility or a refund
amount. A fixed **Empty and uncrushed** row reminds the user to check that by
hand. On the camera view, lime outlines are containers, blue outlines are
barcodes (dashed while reading) and round cream outlines are BCRS mark
suggestions.

## Current output

The active pipeline shows:

- continuously updated plastic-bottle or metal-can boxes and confidence
- a lightweight same-container continuity heuristic based on class and box overlap
- frame-quality screening for blur and extreme brightness
- a diagnostic appearance-change count in the JSON report; it is not a full-rotation check
- decoded conventional 1-D barcodes when ZXing or OpenCV can read them, with a blue
  box around each successfully decoded barcode
- when exactly one barcode is decoded, only the bottle/can candidate enclosing
  that barcode is displayed; unrelated model candidates are suppressed
- a small local face detector suppresses a bottle/can prediction that largely
  consists of a face when no decoded barcode belongs to that prediction
- printed volume for exact barcode matches in a small photo-checked product
  catalog; unknown barcodes keep the volume item unresolved
- local inference time and a resettable inspection session
- a downloadable inspection report containing the accumulated class, frame
  count, varying-view count, decoded barcodes, and latest frame-quality result;
  it contains no image data and explicitly leaves eligibility unverified

The former "Visual changes recorded" checklist row has been removed: frame
hash differences cannot establish a complete rotation or full surface
coverage, regardless of how many times a person turns the bottle. The
current continuity logic is designed for one container in view at a
time and is not a trained object re-identification model. Live frames are
resized to 1280 pixels wide for better barcode detail. **Capture
high-resolution still** uses the camera's full available resolution and adds
to the current inspection rather than clearing it. If live scanning was active,
it resumes after the capture; a stop or reset during capture is respected. The scanner retains
collected evidence through missed frames and pause/resume; use **Start next
container** before showing a different physical container. A new image upload
starts a new scan automatically. A repeatedly decoded live barcode can fill
its checklist item even if the bottle model misses that frame. A single-image
upload uses its one decoded read. Live reads seen only once, or far less often
than the leading read, are treated as tentative; persistent competing reads
still require review.
Barcode association and the face check are display guards, not a retrained
bottle model. The face check runs locally with OpenCV Zoo's YuNet model
(`src/bcrs_vision/models/face_detection_yunet_2023mar.onnx`, MIT license in
the same directory). It suppresses a candidate when a detected face is mostly
inside and centred in its box, even if the model box extends down the torso;
a barcode-matched container is preserved. A missed face or another kind of
false positive may still appear. A wide horizontal bottle held across a face
is no longer rejected merely because the face centre lies inside its box.
When the normal-orientation bottle detector finds nothing, the scanner also
tries quarter-turns and maps any box back onto the camera image. The mark
preview similarly tries rotated views when the upright view has no mark
candidate; these fallback frames take longer than ordinary frames.
The bundled catalog has three examples checked against original team photos:
Nat's Bee Honey Lemon (1.5 L), Rokeby Double Espresso (425 ml), and Rokeby
Dutch Chocolate (425 ml). Their source photo paths are recorded in
`src/bcrs_vision/product_catalog.json`. This is **not** the official BCRS
product registry. A match supports only the printed-volume check, not a
refund decision. The app flags multiple barcodes or a product/container-class
mismatch for review. The matched printed volume can still check the 150 ml to
3 L row during a class mismatch, while the overall assessment remains a manual
check. A different photo-checked catalog can be supplied with
`--product-catalog path/to/catalog.json`.
Use **Save inspection report** to download the current evidence as JSON for
review or troubleshooting. If more than one barcode persists in the scan, the
app flags the scan for review because it may have seen multiple containers.
The saved report is not a refund decision or proof of full surface coverage.

The barcode path first tries ZXing, which can decode some rotated or curved
codes that OpenCV misses. OpenCV's native-size pass can replace a narrow ZXing
scan strip with the fuller barcode area when it decodes the same value. When
OpenCV cannot localize a ZXing decode, a very narrow strip is expanded into an
approximate display region; the yellow outline is not a pixel-precise annotation.
Live scanning runs only these fast native-size passes and requests the next frame
shortly after the previous one finishes. Uploaded photos and high-resolution stills
also retry OpenCV with 2× grayscale or (for small frames) 3× grayscale, then
clockwise and counter-clockwise 90° views. Returned box coordinates are mapped
back to the original image. ZXing decoded a 646×866
team image whose vertical EAN-13 code was not decoded by any OpenCV attempt.
A solid blue box still requires an actual decode; focus, glare, size, tilt, and
limitations of the reader can prevent that even when bars are visible.
During live scan, a separate barcode-only request also checks the camera's
full-resolution image about once per second. It does not run the container or
mark models, so their sampled-frame size stays at 1280 pixels. A successful
detail read can fill the barcode and known-volume rows and briefly display its
box on the live frame. The extra pass improves the pixels available to the
reader; it does not guarantee a decode. The barcode and mark labels are placed
beside their outlines so they do not cover the barcode or mark. A catalog
barcode can establish the displayed Bottle/Can type, while the number next to
that type remains the raw container model box score.
Container boxes are still axis-aligned. Rotating the model's rectangular box
would require oriented-box or segmentation labels and a separately evaluated
model; a visual rotation of the current box would misrepresent its measured
extent. The mark model can still mistake lookalike printed circles such as a
LOW FAT icon for a BCRS mark. Its box does not verify the mark.
The single-container detector keeps its 0.10 threshold by default.
Use `--display-confidence` to change the display floor separately from the
proposal threshold. The experimental batch count uses at least 0.30; it can
miss true objects below that floor. A higher single-container default was
rejected after validation showed worse recall without fewer unmatched boxes. On the
pilot50 held-out photos this recovered 9 of 10 labelled containers at 640-pixel
model input, versus 6 of 10 at the previous 0.25 threshold; this is a small
single-product test and does not establish performance on new containers or
faces. Lower confidence can also admit more false positives, so the barcode
association and face filter remain active. Live frames retain 1280-pixel width
because reducing this to 960 pixels sharply reduced successful barcode reads
on the available photos. Live scan keeps the native camera video visible while
bottle, barcode, and mark boxes update after analysis of each sampled frame.
The status distinguishes the live camera from the slower box update rate.
Rapid motion can make a box trail the current video position; hold the
container steady briefly when checking a box. The displayed milliseconds per
frame include capture, transfer, and analysis; use a high-resolution still for
difficult barcodes. Sideways container views also receive rotated model passes
when the ordinary result is missing, unusually wide, or rejected as a face
overlap. The most compact overlapping container box is selected after the face
guard runs. Weak bottle-versus-can guesses are displayed as "Container" rather
than asserting a type. When a repeatedly decoded barcode matches the small
team-photo product catalog, its reviewed container type is shown; the detector
box score remains the model's actual raw score. Purple mark boxes use only an
outline so they do not cover the printed mark.

The main screen contains automatic findings only. The optional human-assisted
screening form has been removed, together with its manual volume, mark,
empty-state and damage answers. Saved reports use `inspection-report-v3` and
record automatic container, barcode, known-product volume and mark observations.
**Start next container** clears those observations before switching items.

The independent full-resolution barcode pass first decodes the native pixels.
If decoding fails but bars are located, it straightens and enlarges those
regions and tries decoding again. The visible barcode outline is dashed and
labelled **Barcode · reading** until a valid number is decoded; located bars
alone never supply a product match, volume, or green readable-barcode tick.
When located bars are beside a detected face and the container model misses,
the scanner uses that side of the frame for a closer container search, using
quarter-turn views when necessary. The failed 45-degree polygon fallback was
removed; outlines remain axis-aligned.

The app still does not read arbitrary printed volumes or infer emptiness or
damage automatically. Automatic readiness requires independently tested models
and a broader product-held-out evaluation.
No Deposit Mark model is active without `--mark-weights` in the main scanner. The latest
[October mark experiment](experiments/deposit-mark-oct1-2026-10-01.md)
improved the combined test score, but its checkpoint missed one of five
newly reserved marks. The automatically shown mark suggestions described above and the
separate experimental preview at <http://127.0.0.1:8771/> are for testing
only. The checklist reports mark detection, while refund eligibility remains
unverified. Its trained
checkpoint remains a local artifact outside Git.


## Batch count

Choose **Batch count** to detect multiple containers in a wide image or camera
view. This mode preserves native capture pixels, checks three overlapping
square regions as well as the full frame, rejects crop-truncated fragments,
and merges overlapping boxes. A uniquely decoded barcode does not discard
other detected containers in this mode. Each displayed box is numbered.

The batch panel reports current container detections, decoded barcode numbers
and mark boxes. It does not apply the one-container session's barcode, type,
volume or green checks to all objects. Switch to **One container** for the
existing detail inspection. Changing modes clears previous evidence.
This is an experimental count view; a five-photo validation composite produced
three detections with the current pilot model, not five. It is not a verified
five-container capture or per-item eligibility workflow.

Small barcode/mark labels now choose a side and vertical offset that avoid
other detail outlines and labels when space allows. The tracking counter is
capped at `3/3`; a missing tracked item is labelled **Container seen earlier**.
The checks explicitly distinguish **Barcode number read** from located bars
and **Product volume** from a barcode lookup that has not happened yet.


## Barcode and type continuity fixes (7 October)

Native barcode-only responses update the barcode and known-volume checklist
rows immediately, even if the model request is slow or its display overlay
expires. Reusing an overlay does not count as another read. A response from
before a stop or reset cannot change the next inspection. Reader errors appear
in the barcode row instead of silently looking like an endless search.

A recently located bar region is passed as a normalised hint to the independent
native-pixel request. The decoder still checks the whole image, then retries
located crops with white margins, enlargement and alternate thresholding. A hint
never supplies the barcode digits. Both uploaded images and camera stills use
this detailed decoding path. The volume row still requires an actual decoded
number matching a known product.

For a spatially tracked container, the displayed type uses up to nine recent
model predictions. One contrary can prediction does not overturn consistent
bottle views; sustained contrary evidence can correct an initial type. Scores
remain the current model's raw scores. A known, repeatedly decoded product
barcode still takes precedence. Batch detections keep their separate types.

Validation: a generated low-contrast sideways EAN-13 that failed whole-image
decoding was decoded correctly using its native region hint. This is a decoder
regression fixture, not proof that the submitted camera screenshots decode.
The latest screenshot with baked-in overlays still did not decode, even when
cropped; real native camera pixels are required to establish that case.
