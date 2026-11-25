# Pilot-data kickoff — 20 September 2026

> **History.** This is a dated planning record, kept as written. For the final system see [System architecture](architecture.md) and the [documentation index](README.md).

The initial team-Drive snapshot contained **241 image files** across five collector folders. C01 subsequently added 42 full-resolution phone originals, making 84 C01 files but still only 42 distinct C01 photographs. File counts are not counts of independent examples, physical containers, reviewed labels, or model-ready examples; other collectors may add more files after this snapshot.

- C01: 42 Telegram-sized copies grouped into seven provisional physical-container folders (six views each), plus 42 corresponding full-resolution phone originals uploaded directly to the C01 Drive folder. The smaller copies are under ignored local `data/raw/C01/C01-S01/`; the originals are staged under ignored local `data/interim/C01-phone-originals/`. `data/interim/c01-original-to-telegram-map.csv` records a verified one-to-one pixel match. The seven draft boxes were transferred to the correctly oriented original dimensions in `data/annotations/c01-originals-first-pass-unreviewed.jsonl`; they remain unreviewed. Do not combine the original and Telegram copy as separate training examples. The originals contain location metadata and must not be committed or shared publicly without sanitising a derived copy.
- C02: 55 images (12 in `Cans`, 43 in `Bottles`). Physical-container and session boundaries are not established by those folder names.
- C03: 52 images in `BCRS bottles`. The WhatsApp-export names do not establish physical-container identities; confirm whether original camera files are available.
- C04: 48 images, apparently eight named products with six named views each. Confirm that each set is one physical item before assigning IDs.
- C05: 44 images with camera-style filenames. Physical-container and session boundaries need to be supplied by the collector.

The source is the team's `BCRS_Vision_Collection` Drive folder. The other collectors' counts above are from the initial snapshot. No teammate images were moved, renamed, downloaded, or labelled during this kickoff; C01's own originals were subsequently downloaded for the one-to-one comparison described above.

## First annotation trial

1. Have each collector identify the actual physical item and capture session for their files. A product name alone is not sufficient: two bottles of the same product need different IDs. The Drive photos do not need to be rearranged into `C01-S01`-style directories; a separate mapping table is sufficient. Preserve original filenames and Drive locations if reorganising would disrupt teammates.
2. Review capture-session boundaries, including C01-S01, before splitting. A session should represent one continuous setup. Separate materially different setups even when photos were uploaded in one batch.
3. Select approximately 50 images across the five collectors, including both cans and bottles, marked and apparently unmarked packaging, clean views and difficult views. Record selection criteria so the trial is not only the easiest images.
4. Two reviewers should independently draw boxes and label visible attributes following `docs/annotation-guide.md`. Do not convert an unlabelled photo into a manifest record with `objects: []`: that means a *reviewed image containing no target container*.
5. Reconcile disagreements, update ambiguous definitions, then create a reviewed JSONL manifest. Validate it before generating group-safe splits. Keep test examples untouched once assigned.
6. Train a deliberately small detector baseline only after the boxes and physical-item/session IDs are reviewed. Attribute modelling and eligibility rules should follow the same evidence checks; package photos alone do not prove real RVM acceptance.

## Incremental intake

Store unmodified local copies under `data/raw/<collector>/<session>/<container>/<original-filename>` once the IDs are confirmed. Files awaiting session confirmation may be staged in ignored `data/interim/` with a mapping table; do not invent a session from an upload batch. Drive itself can remain flat. `data/raw`, `data/interim`, and `data/annotations` are ignored by Git.

Run the intake indexer whenever more photographs arrive:

```powershell
bcrs-data inventory data/raw --output data/interim/pilot-intake.csv
```

The CSV marks files needing structural review, missing container IDs, and byte-identical duplicates. It does **not** assert image quality, BCRS eligibility, or annotation completeness. New photos should be inventoried and reviewed before joining training; do not silently add them to an already frozen test set.
