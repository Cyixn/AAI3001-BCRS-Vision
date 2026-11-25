# Data strategy

> **History.** This is a dated planning record, kept as written. For the final system see [System architecture](architecture.md) and the [documentation index](README.md).

## Decision

The project will use a hybrid data strategy.

The core dataset will contain Singapore BCRS containers collected and annotated by the team. This dataset will drive attribute classification and final evaluation. Selected public datasets may supplement object-detector pretraining, hard-negative mining, and comparison experiments.

This approach preserves direct evidence of original acquisition and annotation while allowing the project to benefit from broader visual variation.

## Dataset layers

### Core BCRS dataset

Required for:

- Deposit Mark visibility
- local product and packaging variation
- deformation and label-condition labels
- barcode-visibility labels
- controlled capture conditions
- final validation and testing

Only team-collected BCRS data will be used in the final test set.

### Public supplementary data

Potential sources include:

- **TACO** for cans, bottles, litter scenes, clutter, and occlusion. TACO supplies COCO-format annotations and class mappings, but its images are general litter rather than BCRS containers.
- **Open Images V7** for broad bottle and can detection examples. Its annotations are available under CC BY 4.0, while individual image provenance and licensing still require verification.
- **COCO-pretrained weights** supplied with a detector as a transfer-learning starting point. Pretrained weights do not replace project-specific training data.

Public images must be recorded in the provenance register before use. A source being downloadable does not automatically make it suitable for redistribution.

## Permitted uses of public data

- warm-starting a generic bottle-and-can detector
- testing whether public-data pretraining improves the local baseline
- adding difficult backgrounds and non-BCRS containers
- creating a comparison between public-only, own-data-only, and hybrid training

Public data will not be used to claim BCRS-specific attribute performance unless the relevant attribute was genuinely annotated and reviewed by the team.

## Experimental comparison

Subject to sufficient data and compute, the detector study will compare:

1. pretrained model with no project-specific fine-tuning
2. fine-tuning on the team dataset only
3. fine-tuning on public and team datasets

All three variants will be evaluated on the same team-collected held-out test set. This provides a defensible answer to whether external data actually helps the use case.

## Collection design

Each physical container receives a stable `container_id`. Each capture session receives a `session_id`. Metadata should record:

- collector and capture date
- phone or camera model
- image or video origin
- indoor or outdoor setting
- lighting condition
- background type
- camera distance and approximate angle
- single-container or batch scene
- container identities present
- staged condition, if any
- consent or privacy notes

The pilot collection should deliberately include intact and damaged containers, partial occlusion, glare, multiple viewpoints, and crowded scenes. Class targets will be set after the pilot exposes what the team can collect consistently.

## Collection targets

Image count alone is not a reliable measure of dataset strength. The project must also track distinct physical containers, product designs, capture sessions, conditions, and annotated object instances.

### Pilot target

- 30 to 50 distinct physical containers
- 250 to 400 images
- 500 to 1,000 annotated container instances
- at least two phones and two capture locations
- independent review of a shared annotation subset

The pilot exists to test the taxonomy, collection procedure, annotation time, and initial model behaviour. It is not expected to support the final model.

### Reproducible baseline target

- 120 to 180 distinct physical containers
- 800 to 1,500 images
- 2,500 to 5,000 annotated container instances
- useful coverage of both material classes and major condition labels

This should be sufficient to train and diagnose an initial transfer-learning baseline, provided the data is varied and leakage is prevented.

### Final target

- 250 to 400 distinct physical containers
- 2,000 to 4,000 images
- 6,000 to 12,000 annotated container instances
- 30 or more product and packaging designs where collection permits
- deliberate coverage of rare failure conditions
- a held-out team-collected test set containing at least 50 physical containers

With five team members, the final physical-container target corresponds to approximately 50 to 80 containers per member over the project. Multiple views and batch scenes can then produce the image and object-instance totals.

These are planning ranges rather than grading thresholds. A smaller balanced and carefully reviewed dataset is more defensible than a larger dataset dominated by near-duplicate video frames.

## Split policy

- Split by `container_id` and preferably by `session_id`, never by random frame alone.
- Keep related video frames within one split.
- Prevent product duplicates photographed in the same session from leaking across splits.
- Freeze the test set before final model tuning.
- Preserve an untouched challenge subset with difficult lighting, overlap, and deformation.

## Annotation quality

- Write definitions before bulk annotation.
- Run a small pilot annotation with at least two team members.
- Measure agreement on subjective attributes such as deformation.
- Resolve disagreements and revise the guide before scaling up.
- Review every test-set annotation independently.
- Keep annotation versions and change notes.

## Provenance register

Every external dataset or image source must record:

```text
source_name
source_url
version_or_access_date
image_or_subset_identifiers
licence
permitted_uses
required_attribution
local_transforms
included_splits
reviewer
```

The repository should contain provenance metadata and retrieval instructions, not third-party images whose redistribution rights are uncertain.
