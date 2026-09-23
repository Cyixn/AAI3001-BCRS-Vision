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
- decoded conventional 1-D barcodes when OpenCV can read them
- local inference time and a resettable inspection session

The varying-frame count cannot establish how much of the container has been
seen. The current continuity logic is designed for one container in view at a
time and is not a trained object re-identification model. Live frames are
resized to 960 pixels wide for responsiveness. **Capture high-resolution still**
uses the camera's full available resolution for barcode reading; uploading an
original phone photo may work better still. A visually clear barcode may fail
to decode because of focus, glare, size, angle, or limitations of the reader.

The application does not yet infer labelled volume, Deposit Mark visibility,
empty state, or damage. Those checklist items remain visibly unavailable rather
than being guessed. They require product lookup or reviewed positive and
negative examples plus trained attribute models before the rule layer can issue
a refund-readiness result.
