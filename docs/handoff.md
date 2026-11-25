# Handoff: barcode-first verdict

> **History.** This is a dated planning record, kept as written. For the final system see [System architecture](architecture.md) and the [documentation index](README.md).

Date: 2026-10-28. Branch: `testing` (do not merge or push without the user's say-so).

## Start here

1. Read the spec: `docs/superpowers/specs/2026-10-28-barcode-verdict-design.md`.
2. Read the plan: `docs/superpowers/plans/2026-10-28-barcode-verdict.md`.
3. Execute the plan task by task (TDD). Task 5 step 6 is a hard stop for the user's check.

## Why this exists

- The project complements Singapore's BCRS reverse vending machines.
- The YOLO bottle/can model is unreliable on some products (Vida cans, Pokka Sencha bottles,
  Coke Zero). Retraining with Grounding DINO labels failed its pass rule
  (`docs/experiments/grounding-dino-yolo-retrain.md`). Averaging 3 runs helped only a little.
- Real machines check the registered barcode and the deposit mark (within 10 mm of the
  barcode). So the scanner should do the same, with the camera's type as a cross-check.

## The rule (user-approved)

- **Accepted:** barcode in our product list + BCRS mark next to that barcode + camera does not
  contradict the listed type.
- **Rejected:** camera consistently sure of the other type (swapped label).
- **Not accepted, try again:** everything else, including unknown barcodes. No camera-only
  acceptance.
- The user prefers rejecting some genuine cans over ever accepting a swapped label.

## Product list workflow

- Claude drafts entries from the team's photos (name, volume, type, evidence); the user
  checks every entry; only accepted ones go into `src/bcrs_vision/product_catalog.json`.
- Photos: `data/interim/drive-2026-10-26/` (incl. `BCRS_Logo_Collation (Close-Up)/`).
  Reviewed types: `data/annotations/logo-closeups-queue.jsonl` (139 checked),
  `drive-2026-10-26-queue.jsonl`, `container-drive-v1.jsonl`. All data is git-ignored.

## Commands

- JS tests: `node --test tests/*.js` (54 passing at handoff).
- Python tests: `python -m unittest discover -s tests -p "test_*.py"` (166 passing). Never
  `-m unittest tests.x`; tests/ is not a package.

## Constraints

- Ask before downloads/installs. Ask before merge or push.
- User style: lead with the outcome, numbered steps, ≤5 items per list, one next action.
