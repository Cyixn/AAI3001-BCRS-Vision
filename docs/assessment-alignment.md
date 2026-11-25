# Assessment alignment

> **History.** This is a dated planning record, kept as written. For the final system see [System architecture](architecture.md) and the [documentation index](README.md).

This checklist maps project work to the published assessment areas. It should be reviewed whenever scope or architecture changes.

## Dataset

Target evidence:

- a team-collected Singapore BCRS dataset
- documented acquisition conditions and physical container identities
- an annotation guide written before full-scale labelling
- independent review of subjective labels
- dataset statistics, version history, and provenance
- controlled use of licensed public data
- leakage-safe train, validation, and test splits

The strongest submission should explain what the team contributed beyond downloading an existing dataset.

## Model development

Target evidence:

- justified separation of detection, attribute classification, and rules
- reproducible baselines before optimisation
- comparison of own-data and hybrid-data training
- documented model, loss, optimiser, augmentation, and threshold choices
- controlled experiments or ablations rather than a single final training run
- analysis of errors, class imbalance, calibration, and uncertainty
- a justified final architecture based on recorded results

Using a pretrained YOLO detector alone is a baseline, not sufficient evidence of strong model development.

## Model deployment

Target evidence:

- a reliable local deployment path
- a working cloud inference path
- a stable API contract between the model and interface
- an exported or optimised model where it improves measured performance
- latency, throughput, and model-size measurements
- a local fallback and recorded video for the live demonstration

## User interface

Target evidence:

- a mobile-friendly capture workflow
- readable object overlays and batch summaries
- per-container explanations
- uncertainty and limitations communicated clearly
- recovery from poor inputs and service errors
- usability testing with people outside the development team
- changes made in response to observed usability problems

## Scalability

Target evidence:

- performance across increasing numbers of containers
- separation between detector, classifier, rules, API, and interface
- configuration-driven classes and thresholds
- a documented path to video, additional container types, and official registry integration
- constraints that would affect higher-volume or edge deployment

## Final delivery controls

- approval abstract and block diagram match the implemented scope
- repository reproduces training, evaluation, and deployment
- final poster reports the same metrics and dataset version as the repository
- live-demo configuration is tagged and frozen
- claims distinguish completed results from proposed extensions
- third-party licences and attributions are complete
- required GenAI-use declaration is accurate and submitted in the required location
