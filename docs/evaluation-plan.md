# Evaluation plan

> **History.** This is a dated planning record, kept as written. For the final system see [System architecture](architecture.md) and the [documentation index](README.md).

## Evaluation principles

- Use one frozen test set for final reporting.
- Report per-class and per-condition results, not one aggregate accuracy.
- Separate model metrics from complete-system outcomes.
- Include failure examples and explain likely causes.
- Repeat material experiments with recorded seeds and configurations.

## Object detection

Report:

- precision and recall
- mAP at IoU 0.50
- mAP averaged from IoU 0.50 to 0.95
- performance for plastic bottles and metal cans separately
- performance by number of containers in the scene
- performance under partial and heavy occlusion
- duplicate and missed-detection counts

## Attribute classification

For every output, report:

- precision, recall, and F1 score
- class support
- confusion matrix for categorical attributes
- precision-recall curves where thresholds matter
- calibration or reliability analysis for confidence scores

Macro-averaged measures should accompany micro or weighted averages when classes are imbalanced.

## End-to-end assessment

Report:

- false-acceptance rate
- false-rejection rate
- manual-check rate
- coverage at the selected confidence thresholds
- agreement with recorded RVM outcomes where available
- reason-code accuracy

The uncertain outcome is part of the design. Results should therefore show how error rates change as the confidence threshold changes.

## Robustness slices

Evaluate relevant subsets separately:

- single container and batch scenes
- indoor and outdoor captures
- bright, dim, and uneven lighting
- glare and blur
- frontal and oblique views
- intact and deformed containers
- clear, partial, and heavy occlusion
- different phone cameras

## Efficiency and deployment

Measure:

- model size
- preprocessing, inference, and postprocessing latency
- complete request latency
- frames or containers processed per second
- CPU and GPU performance where available
- cloud cold-start and warm-request behaviour

## Planned studies

1. Public-only, own-data-only, and hybrid detector training
2. Single combined eligibility classifier versus attribute model plus rules
3. Standard loss versus imbalance-aware loss
4. Static image versus multi-view or video evidence, if implemented
5. Original PyTorch model versus an exported or quantised deployment model

The final report should distinguish planned experiments from completed experiments and avoid claims unsupported by recorded results.
