# Dataset workflow

## 1. Register physical containers

Give every physical item a stable ID before photography. Use the collector code and a sequence number, for example `C03-007`. The same ID follows that item through every angle, scene, and later RVM trial.

## 2. Create capture sessions

A session is one continuous setup with a particular device, place, background, and lighting condition. Use an ID such as `C03-S02`. Start a new session when the setup changes materially.

An upload batch or Drive folder is not automatically a capture session. Drive uploads may stay in a flat collector folder; record the physical-container and session mapping separately, then use those IDs in the local dataset and annotation manifest. The local intake indexer currently derives IDs from the directory layout below.

## 3. Preserve original images

Copy captures into `data/raw/<collector>/<session>/`. Do not rename or edit the phone originals until a backed-up copy exists. Remove GPS metadata from any version shared outside the team.

## 4. Build the manifest

Create one JSON object per image using `data/examples/pilot-manifest.example.jsonl` as the template. One line can describe a single-container photograph, a batch scene, or a negative image with an empty `objects` list.

Coordinates use `[x_min, y_min, x_max, y_max]` in image pixels. Attribute labels describe only what is visible in the current image.

Record the environment, lighting, background, composition, blur, glare, and phone model at capture time. These fields are needed for the robustness results in the evaluation plan.

## 5. Validate annotations

```powershell
bcrs-data validate data/annotations/pilot.jsonl --images-root data
```

Validation checks identifiers, labels, image dimensions, bounding boxes, source provenance, and leakage between any existing splits.

## 6. Generate fixed splits

```powershell
bcrs-data split data/annotations/pilot.jsonl data/splits/pilot-v1.jsonl --seed 3001
```

Images linked by a capture session or physical-container ID stay together. This prevents nearly identical views of the same item from appearing in both training and evaluation data.

## 7. Review balance

```powershell
bcrs-data stats data/splits/pilot-v1.jsonl --output data/splits/pilot-v1-summary.md
```

Review class, condition, source, and split counts before training. Collection should be adjusted when important failure conditions or difficult scenes are underrepresented.

## 8. Export detector data

```powershell
bcrs-data export-yolo data/splits/pilot-v1.jsonl data data/processed/pilot-yolo
```

The export creates copied images, YOLO bounding-box labels, and `dataset.yaml`. Attribute labels remain in the source manifest for the separate classification stage.
