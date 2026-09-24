# Local detector application

The detector application accepts a JPEG, PNG, or WebP upload, can capture a
still frame, and can continuously inspect frames from the hosting laptop's
camera. It runs the trained detector on the computer hosting the server and
overlays container boxes in the browser.

## Start the app

Install the training extra and provide a trained checkpoint:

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

The application listens on loopback only. Images are sent to the local Python
process for inference and are not retained by the server. Accepted uploads are
limited to 20 MB and 50 megapixels.

## Current output

The active pipeline shows:

- continuously updated plastic-bottle or metal-can boxes and confidence
- a lightweight same-container continuity heuristic based on class and box overlap
- frame-quality screening for blur and extreme brightness
- a count of visually varying frames as a prompt to rotate the container
- decoded conventional 1-D barcodes when OpenCV can read them, with an amber
  box around each successfully decoded barcode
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
Use **Save inspection report** to download the current evidence as JSON for
review or troubleshooting. If more than one distinct barcode is decoded, the
app flags the scan for review because it may have seen multiple containers.
The saved report is not a refund decision or proof of full surface coverage.

The barcode decoder receives BGR pixels, as required by OpenCV, and retries
with 2× grayscale or (for small frames) 3× grayscale if its first pass cannot
read the code, then with clockwise and counter-clockwise 90° views. Returned
box coordinates are mapped back to the original image. This recovered a
barcode in a second original Nat's Bee photo that failed the first pass.
An amber box still requires an actual decode; focus, glare, size, tilt, and
limitations of the reader can prevent that even when bars are visible.

The application does not yet infer labelled volume, Deposit Mark visibility,
empty state, or damage. Those checklist items remain visibly unavailable rather
than being guessed. They require product lookup or reviewed positive and
negative examples plus trained attribute models before the rule layer can issue
a refund-readiness result.
In particular, no Deposit Mark box is drawn until a mark-localization model
passes held-out testing. Two
[provisional localization experiments](experiments/deposit-mark-starter.md)
were trained, including one augmented with four original C01 views, but neither
produced usable mark boxes at a practical confidence threshold. Their
checkpoints are not used by the app.
