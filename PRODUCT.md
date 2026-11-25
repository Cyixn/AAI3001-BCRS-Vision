# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

Primary: people returning many beverage containers under Singapore's Beverage Container Return Scheme (BCRS) — hawker stalls, F&B outlets, offices, event operators, cleaners. They hold up a batch of bottles and cans to a laptop camera (or open a photo) to find likely return failures before travelling to, or occupying, a reverse vending machine (RVM). Single-container scanning is supported but is not the main target.

Secondary: course assessors and demo viewers (AAI3001 project). Model telemetry stays available for them but is not the lead.

## Product Purpose

A computer-vision pre-screening scanner. For each detected container it tracks the item, then reports visible evidence: container found, barcode read, volume from the local product catalogue, BCRS Deposit Mark, and (experimental) bottle shape. Success is a returner knowing, item by item, which containers look ready and which need attention, without waiting at the machine.

## Positioning

It does not replace official BCRS acceptance. Each item gets a verdict that mirrors the RVM: Accepted (barcode read with the BCRS mark next to it), Rejected (a listed barcode whose container type the camera clearly contradicts), or Not accepted, try again (anything else). Damage is shown but only matters when it stops the barcode or mark being read. Emptiness and RVM acceptance are never declared verified.

## Operating Context

Runs locally (`bcrs_vision.detector_app`, port 8768) in a desktop browser with a laptop or USB camera, or as a hosted CPU Hugging Face Space that phones open over HTTPS; both also open still images. Items are colour-coded on the live feed and listed in a register beside it. A scan can be exported as a JSON report.

## Capabilities and Constraints

- One multi-container workflow; no individual/bulk mode switch.
- Live tracks need two detections; an item leaving view is removed after 3 seconds; IDs are never reused in a session.
- Volume is checked only from a decoded barcode matched in the local catalogue (150–3000 ml).
- Shape assessment is experimental: a WaRP-trained bottle head and a can head (Portland State plus team cans) on one shared backbone; neither assesses holes or hidden liquid, and neither changes the verdict.
- Cards and batches show crushed-shape confidence from `probabilities.crushed`. This is a model score, not physical damage severity. Physical `damage_percent` / `damage` remains separate in exports and rules; confidence is never converted into damage.
- Bulk scanning: several photos can be opened at once; photos and stills are collected into a batch with a summary (look fine / need a look / checking, average damage), filters and a compact view. Live items join the batch only when the user adds them, to avoid double counting.
- Light and dark themes; dark is preferred by the team, and the scanner follows the system setting until the user picks one.
- Static assets are served from a fixed whitelist in `detector_app.py`.

## Brand Commitments

- Name: BCRS Vision.
- Visual reference pinned by the user (2026-10-26): follow lattice.com closely — its light, calm, rounded look, deep green action colour and soft tinted panels.

## Evidence on Hand

No customer quotes, testimonials or accuracy figures for end users. Do not invent acceptance rates or model accuracy claims in the UI.

## Product Principles

1. Honest uncertainty over confident guesses: every check says what was and was not observed.
2. Plain words for returners; technical telemetry is secondary.
3. Each item is followed by one colour from the feed to its checklist.
4. Never imply official BCRS acceptance.
