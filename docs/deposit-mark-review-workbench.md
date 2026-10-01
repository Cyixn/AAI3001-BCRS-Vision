# Deposit Mark photo review

The local review page runs at <http://127.0.0.1:8769/>. Its current queue has
20 Drive photos with 13 user-confirmed physical-item IDs. The linked
IMG_5305–5307 views form one split group, leaving 12 split groups in this
batch.
These are draft mark annotations only; saving does not add them to training or
enable mark detection in the scanner.

The originals are in `data/interim/bcrs-mark-drive/`. Some contain GPS metadata.
The review images in `data/interim/bcrs-mark-review-images/` have been oriented
upright and saved without EXIF metadata. Draw boxes on these review images so
coordinates match their displayed orientation. Keep originals private.

For each photo, draw a tight box around every clearly identifiable **10¢ SG
RETURN** mark, including the arrows and text. Drag or click two opposite
corners. Use **Undo last box** or **Clear boxes** to correct a draft. Press Esc
to cancel a started corner. Choose **Save mark boxes & next** only when at
least one mark box is present. Choose **No identifiable mark & next** when no
mark can be identified in the visible area; that does not mean the physical
container has no mark. Use **Skip unclear photo** for blur, glare, ambiguity,
or an unusable view. Each save immediately updates the Git-ignored queue at
`data/annotations/deposit-mark-drive-review.jsonl`.

To restart from the repository root with Python 3.11 or newer:

```sh
PYTHONPATH=src python3 -m bcrs_vision.mark_workbench \
  data/annotations/deposit-mark-drive-review.jsonl --data-root data --port 8769
```

Preparing a new queue from an intake CSV requires Pillow (`pip install -e
".[review]"`). Pass `--intake` and `--originals` to the command above **only
when the queue does not yet exist**; preparation refuses to overwrite saved
reviews.

The intake mapping is in `data/interim/deposit-mark-drive-intake-2026-09-25.csv`.
Its session IDs remain unconfirmed. The collector confirmed that IMG_5306
and IMG_5307 show the same two cans; both photos are linked to physical IDs
DM-005 and DM-006 and grouped with IMG_5305 for splitting. Other shelf views
may contain background items whose identities are not yet mapped. Before
making a train/validation/test split, resolve that overlap or keep related
shelf views in one split. The number of independent physical items, not the
number of photos or mark boxes, governs the strength of the evaluation. Earlier Deposit Mark
models missed held-out positives, so this batch remains an experiment until
reviewed boxes and unseen-item results support integration.
