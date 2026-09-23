# Local detector application

The detector application accepts a JPEG, PNG, or WebP upload and can capture a
still frame from the hosting laptop's camera. It runs the trained detector on the
computer hosting the server and overlays the resulting container boxes in the
browser.

## Start the app

Install the training extra and provide a trained checkpoint:

```powershell
$env:YOLO_CONFIG_DIR = (Resolve-Path ".yolo-config").Path
bcrs-detect-app `
  --weights runs/detect/pilot50-yolo26n-seed3001/weights/best.pt `
  --port 8768
```

Open <http://127.0.0.1:8768>. Choose an existing photograph or select **Use
camera**, hold up a beverage container, and select **Capture & detect**.

The application listens on loopback only. Images are sent to the local Python
process for inference and are not retained by the server. Accepted uploads are
limited to 20 MB and 50 megapixels.

## Current output

The page shows:

- one box for each detected container
- plastic-bottle or metal-can class
- detection confidence
- complete local inference time

It does not yet infer Deposit Mark visibility, barcode visibility, deformation,
liquid, or eligibility. Those outputs require the attribute-model stage.
