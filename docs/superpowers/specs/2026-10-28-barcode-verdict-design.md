# Barcode-first verdict, mirroring the BCRS reverse vending machine: design

Date: 2026-10-28. Approved in chat by the user on 2026-10-28.

## Why

The project is a complement to Singapore's real BCRS "Return Right" reverse vending machines
(RVMs). The YOLO bottle/can model is unreliable on some products (it called a held Coke Zero
can "bottle" in 111 of 112 frames; Vida cans and Pokka Sencha bottles flip between classes;
see `docs/experiments/grounding-dino-yolo-retrain.md`). Real RVMs do not rely on shape alone:
they look the barcode up in the registered-product list and check the deposit mark.

The scanner already reads barcodes, draws a box on them, looks them up in
`src/bcrs_vision/product_catalog.json`, and lets the catalog's type replace the model's guess
(`displayContainerClass` in `live-boxes.js`). The catalog has only 3 products (all bottles), so
in practice the lookup almost never fires. Mismatches are computed (`classConflict` in
`inspection-report.js`) but never acted on, and there is no accept/reject verdict.

## What the real machine checks (public sources)

- Only BCRS-approved, producer-registered barcodes are refunded; unreadable barcodes are
  returned to the customer (bcrs.sg FAQ; NEA consumer page).
- The BCRS deposit mark is required, placed **within 10 mm of the barcode** (bcrs.sg FAQ).
- Typical RVMs (TOMRA) also check shape by camera, material by metal sensor, emptiness by
  weight, and motion for fraud. Which vendor builds Singapore's machines was not confirmed.
- Containers must be empty, uncrushed, barcode visible.

## Goal

Each container gets a machine-style verdict, using webcam-only equivalents of the machine's
checks:

| Verdict | When |
|---|---|
| **Accepted** | barcode read and in the product list, **and** BCRS mark seen next to that barcode, **and** the camera does not contradict the listed type |
| **Rejected: type does not match barcode** | barcode in the list, but the camera is consistently sure of the other type (swapped label) |
| **Not accepted, try again** | anything else: barcode not read, barcode not in the list, conflicting barcodes, mark not seen, or mark not next to the barcode |

The user's priority: **never accept a swapped label**, even at the cost of rejecting some
genuine containers while the model is weak.

Success: the verdict logic is covered by tests for every row above, and the product list
holds every barcoded product found in the team's photos, each checked by the user.

## Non-goals

- Weight/emptiness, metal sensing, motion fraud detection (no webcam equivalent). Stated as
  limitations on screen/report where the verdict is shown.
- Retraining any model.
- Getting the official BCRS registered-product list (a later step if the team obtains it).
- Open Food Facts lookup (later, to fill gaps).

## Anti-goals

- Accepting when the camera is consistently sure of the other type.
- Accepting a barcode that is not in the product list (no camera-only acceptance).
- Catalog entries the user has not checked.
- Presenting the verdict as an official refund decision (the report keeps
  `official_refund_decision: false`; the list stays labelled "team photos, not the official
  registry").

## Decided

### 1. Product list from the team's photos (Claude drafts, user checks)

- Sources: every photo where the existing barcode reader (`zxing-cpp`) decodes a code: the
  256 BCRS-logo close-ups (`data/interim/drive-2026-10-26/BCRS_Logo_Collation (Close-Up)/`)
  and the rest of the Drive intake (`data/interim/drive-2026-10-26/`). Test-split products
  are included (the list serves the live scanner, not training).
- Per barcode, Claude drafts: product name and volume (ml) read off the label in the photos,
  type from the user's workbench review where one exists (logo queue / drive queue /
  container-drive-v1), else from the photo, and the evidence photo paths.
- The user checks every draft in one pass and accepts, fixes or rejects it. Only accepted
  entries go into `product_catalog.json`, keeping its existing rules
  (`verification: "photo_checked"`, name, volume, evidence images, 8–14 digit barcode).

### 2. Verdict rule

- **Camera contradicts the type** when, over the item's recent type votes (the last 9 frames
  kept in `t.typeVotes`), at least 6 votes are the other type with score ≥ 0.5 **and** their
  mean score is ≥ 0.8. In single-photo mode: the best detection is the other type with
  score ≥ 0.8. *(Thresholds are Claude's call, from the user's "consistently sure".)*
- **Mark next to the barcode:** the mark box (score ≥ 0.75, the existing "mark seen"
  threshold) lies within one barcode short-side length of the barcode box, measured edge to
  edge in frame pixels. *(Claude's stand-in for the 10 mm rule: a barcode's short side is
  roughly 20–30 mm, so this is generous.)*
- The verdict appears on each item card and in the inspection report, with the reason.
- **Type shown on screen:** the listed type when the barcode is known (as today); on a
  rejection the card says both types ("barcode says can, camera sees bottle").

### 3. Builder-check answers (Claude's calls; the user asked for no further questions)

1. **Where the verdict is saved:** the scan export the app actually downloads
   (`exportScan()` in `detector.js`). Each item gets a `verdict` block; the export gains
   `official_refund_decision: false` and moves to `schema_version: 3`. The unused
   `inspection-report.js` is left alone.
2. **Mark and barcode seen together:** each track keeps the latest box per barcode code
   (`t.codeBoxes`, with the time it was read). The mark must sit next to the box of the
   *confirmed* code (`trackProduct`), and the two must have been seen within 1.5 s of each
   other. No extra requests: the mark call already refreshes every ≤1.2 s.
3. **Verdict vs. the checklist:** the verdict is a new headline on each card and a field in
   batch records; the checklist and `itemState` stay as they are. "Accepted" also needs no
   failed or warning check and no heavy damage: volume outside 150 ml–3 L, a crushed bottle
   or heavy damage give "Not accepted, try again" (the real machine returns crushed and
   out-of-scope containers).
4. **Mark check off or unavailable:** "Not accepted, try again", reason "mark check is off".
5. **Single photo:** one barcode read is enough (a photo is all there is).
6. **Distance units:** boxes are 0–1 of the frame; convert to pixels with the frame's width
   and height before measuring, so the aspect ratio counts.

## Left to the builder

- Exact UI copy and styling of the verdict (follow the existing checklist style).
- Draft and review file formats for the product list, and the evidence sheet layout.
- Test names and structure (existing `node --test tests/*.js` and unittest suites).
