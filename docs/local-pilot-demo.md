# Annotation review preview

> This page documents the human-annotation review interface. For trained model
> predictions on uploaded photos or camera snapshots, use the
> [local detector application](detector-app.md).

The local preview demonstrates the path from **human annotation** to **rule-based result** using seven C01 images. It is not yet an AI detector or attribute classifier. Every box and attribute in this preview is a first-pass draft and must be independently reviewed.

From the repository root:

```powershell
python -m pip install -e .
bcrs-demo data/annotations/c01-originals-first-pass-unreviewed.jsonl --images-root data
```

Open <http://127.0.0.1:8765> on the same computer. The server listens only on loopback and reads only images named by the manifest. It does not upload photos or save edits.

If using the bundled Python without installing the package, set `PYTHONPATH=src` and run `python -m bcrs_vision.demo ...`.

The full-resolution originals and draft annotations are under ignored `data/interim/` and `data/annotations/`; they are deliberately not committed to Git. The older Telegram-sized copies remain under ignored `data/raw/` for comparison. Both versions depict the same shots and must not be counted as independent examples. A fresh checkout will need authorised team image copies and a reviewed annotation manifest before this preview can show those examples.

## What the preview means

- The outline comes from a human-drawn bounding box, not a detection model.
- Attribute values describe that image's visible evidence, not a product-level truth.
- The status and reason codes come from `visible-evidence-v1` assessment rules.
- The seven selected front or side views all need manual checks because required evidence is not fully visible. This is an honest expected outcome, not an inference failure.
- The UI is a local workflow demonstration, not the final mobile capture/inference application.

The data tools refuse to create training splits or YOLO exports unless every input record has `review_status: "reviewed"`. Merely passing structural validation does not establish annotation accuracy.

## Work before a trained system

1. Confirm collector, physical-item, and session IDs for the entire team dataset. C02, C03, and C05 currently require substantial grouping work.
2. Obtain direct phone originals where available. Retain the Telegram copies as pilot/robustness data, with source and quality noted. Replacing an image requires adjusting box coordinates if its dimensions differ.
3. Have two people independently annotate a diverse starter subset, compare their work, adjudicate discrepancies, and mark only reconciled records as reviewed.
4. Freeze group-safe train/validation/test splits. Select a detector package after confirming model and code licensing with the team.
5. Train and evaluate a detector, then an attribute model. Only then replace the human-annotation preview with actual model predictions and measured confidence.
6. Integrate phone capture and a deployed inference API after local inference is reproducible. Validate latency and all end-to-end claims with held-out images.
