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

## Current output

The active pipeline shows:

- continuously updated plastic-bottle or metal-can boxes and confidence
- a lightweight same-container continuity heuristic based on class and box overlap
- frame-quality screening for blur and extreme brightness
- a count of visually varying frames as a prompt to rotate the container
- decoded conventional 1-D barcodes when ZXing or OpenCV can read them, with an amber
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

The varying-frame count cannot establish how much of the container has been
seen. The current continuity logic is designed for one container in view at a
time and is not a trained object re-identification model. Live frames are
resized to 1280 pixels wide for better barcode detail. **Capture
high-resolution still** uses the camera's full available resolution and adds
to the current inspection rather than clearing it. The scanner retains
collected evidence through missed frames and pause/resume; use **Reset
inspection** before showing a different physical container. A decoded barcode
can fill its checklist item even if the bottle model misses that frame.
Barcode association and the face check are display guards, not a retrained
bottle model. The face check runs locally with OpenCV Zoo's YuNet model
(`src/bcrs_vision/models/face_detection_yunet_2023mar.onnx`, MIT license in
the same directory). It suppresses a candidate only when a detected face
covers much of its box; a barcode-matched container is preserved. Other kinds
of false positives may still appear.
The bundled catalog has three examples checked against original team photos:
Nat's Bee Honey Lemon (1.5 L), Rokeby Double Espresso (425 ml), and Rokeby
Dutch Chocolate (425 ml). Their source photo paths are recorded in
`src/bcrs_vision/product_catalog.json`. This is **not** the official BCRS
product registry. A match supports only the printed-volume check, not a
refund decision. The app flags multiple barcodes or a product/container-class
mismatch for review. A different photo-checked catalog can be supplied with
`--product-catalog path/to/catalog.json`.
Use **Save inspection report** to download the current evidence as JSON for
review or troubleshooting. If more than one distinct barcode is decoded, the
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
An amber box still requires an actual decode; focus, glare, size, tilt, and
limitations of the reader can prevent that even when bars are visible.
The live box is drawn over the continuously moving camera preview, so rapid
movement can still put it behind the current object position. The displayed
milliseconds per frame include capture, transfer, and analysis; use a steady
container or a high-resolution still for difficult barcodes.

The application does not yet read volume from labels for unknown products, or
infer Deposit Mark visibility, empty state, or damage. Those checklist items
remain visibly unavailable rather than being guessed. They require additional
product evidence or reviewed positive and negative examples plus trained
attribute models before the rule layer can issue a refund-readiness result.
No Deposit Mark model is active in the main scanner. The latest
[October mark experiment](experiments/deposit-mark-oct1-2026-10-01.md)
improved the combined test score, but its checkpoint missed one of five
newly reserved marks. The separate experimental preview at
<http://127.0.0.1:8771/> can draw candidate mark boxes for testing; those
boxes do not affect the scanner checklist or refund outcome. Its trained
checkpoint remains a local artifact outside Git.
