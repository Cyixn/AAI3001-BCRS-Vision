# Project scope

> **History.** This is a dated planning record, kept as written. For the final system see [System architecture](architecture.md) and the [documentation index](README.md).

## Working title

Vision-based pre-screening of beverage containers for Singapore's Beverage Container Return Scheme

## Approval context

The project team presented the proposed combination of object detection, image classification, hosted inference, and phone-based image or video capture to the lecturers. The lecturers indicated that the concept was feasible and sufficient as a module project. The approval was verbal and the exact wording was not recorded, so the Week 3 abstract and block diagram remain the authoritative scope submitted for formal approval.

## Problem statement

BCRS containers are accepted individually at official return points. A person handling a large batch may only discover unsuitable containers while using the return machine. This creates avoidable handling time and can slow the return process.

The project will investigate whether ordinary phone images or short videos can identify containers that show visible evidence of likely acceptance, likely rejection, or insufficient evidence before the user reaches the machine.

## Intended users

The primary users are organisations and individuals who accumulate batches of containers:

- F&B outlets and hawker stalls
- Offices and event venues
- Cleaning and facilities teams
- Recycling and waste-handling operators
- Community collection groups

The general public is a secondary user group.

## Minimum viable system

The minimum viable system will:

1. Accept an image containing one or more beverage containers.
2. Detect and locate plastic beverage bottles and metal beverage cans.
3. Estimate a defined set of visible attributes for each detected container.
4. Produce a likely-eligible, likely-ineligible, or manual-check result.
5. Explain which visible attributes caused the result.
6. Present aggregate counts and per-container details in a mobile-friendly interface.
7. Run through a documented local deployment path.

## Target attributes

The initial attribute model will cover:

- container category: plastic bottle or metal can
- deformation: intact, lightly deformed, severely deformed, or unclear
- label condition: intact, damaged, missing, or not visible
- BCRS Deposit Mark visibility: visible, not detected, or unclear
- barcode visibility: clearly visible, degraded or partly visible, not detected, or unclear
- residual liquid evidence: none visible, visible, or cannot determine

Volume reading, barcode decoding, official product-registry lookup, and video-based evidence aggregation are extension features. They will only enter the committed scope after the baseline system works.

## Explicit non-goals

The project will not claim to:

- guarantee that an RVM will accept a container
- infer whether an opaque container is empty from appearance alone
- determine physical volume from apparent image size alone
- confirm official barcode registration without an authoritative registry
- replace BCRS Ltd., NEA, or the official return infrastructure

## Research questions

1. How accurately can individual containers be detected as scene clutter and overlap increase?
2. Which visible eligibility attributes can be classified reliably from phone imagery?
3. How do glare, viewpoint, deformation, and partial occlusion affect Deposit Mark and barcode visibility estimates?
4. Does an explicit uncertain outcome reduce false acceptance and false rejection compared with forced binary classification?
5. What accuracy and throughput can be achieved on local and cloud deployment targets?

## Success criteria

Numeric thresholds will be set after the pilot dataset establishes realistic class frequencies and failure modes. The final criteria will include:

- detector precision, recall, and mAP on a held-out BCRS test set
- per-attribute F1 scores rather than accuracy alone
- false-acceptance and false-rejection rates for the rule engine
- performance by scene difficulty and container count
- end-to-end latency and throughput
- reproducible setup, training, evaluation, and deployment instructions
- successful use by a person who did not build the system

## Constraints and assumptions

- The camera input is standard RGB imagery from a phone or webcam.
- The team can collect containers carrying the Singapore BCRS Deposit Mark.
- Five laptops and five phones are available for development and data collection.
- At least one NVIDIA RTX 4070 Ti SUPER desktop is available for model training, with a possible second desktop GPU.
- Model training will initially run on local hardware rather than depending on a cloud notebook.
- Dataset splits are based on physical container identity and capture session.
- The final test set is not used for model selection.
- Every external image and pretrained model must have traceable provenance and compatible usage terms.
