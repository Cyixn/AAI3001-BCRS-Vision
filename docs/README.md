# Documentation index

Documents fall into two groups. **Current** documents describe the final
scanner and are kept up to date. **History** documents are dated records
(plans, experiments, check-ins). They are left as written, so details such as
model names, outcomes and next steps may no longer match the final system.

## Current

| Document | What it covers |
| --- | --- |
| [Project README](../README.md) | What the scanner does, verdict rule, models, how to run it, known limits |
| [System architecture](architecture.md) | Pipeline stages, verdict logic, deployment, code map |
| [Scanner guide](detector-app.md) | Running the scanner, workflow, detection and tracking details, shape check |
| [Cloud deployment](cloud-deployment.md) | Hugging Face Space build, ONNX export, optional can model |
| [Space card](../deploy/huggingface/README.md) | README shown on the Hugging Face Space |
| [Product](../PRODUCT.md) and [Design](../DESIGN.md) | Users, tone and visual design of the scanner page |
| [Dataset workflow](dataset-workflow.md) | Registering containers, capture, annotation and split commands |
| [Annotation guide](annotation-guide.md) | Label definitions |
| [Annotation workbench](annotation-workbench.md) | Continuing team annotations in the browser tool |
| [Deposit Mark photo review](deposit-mark-review-workbench.md) | Reviewing mark boxes in the browser tool |
| [Annotation review preview](local-pilot-demo.md) | Viewing human annotations through the rules preview |
| [Detection metrics reference](detection-metrics-reference.md) | What each Ultralytics metric means |
| [Data folder](../data/README.md) | Local data layout (images are not in Git) |
| [Contributing](../CONTRIBUTING.md) | Branching and review |
| [Templates](templates/) | Dataset card, experiment record, container register |

## History: planning and check-ins

The original proposal planned one multi-label attribute classifier and a
likely-eligible / likely-ineligible / manual-check rule engine. The final system
uses separate models and a barcode-first verdict instead; see
[System architecture](architecture.md).

| Document | Date |
| --- | --- |
| [Week 3 approval abstract](proposal/week-3-approval-abstract.md) | Week 3 |
| [Project scope](project-scope.md) | Week 3 |
| [Data strategy](data-strategy.md) | Early planning |
| [Evaluation plan](evaluation-plan.md) | Early planning |
| [Assessment alignment](assessment-alignment.md) | Early planning |
| [Roadmap](roadmap.md) | Early planning |
| [Open decisions](open-decisions.md) | Early planning |
| [Pilot collection plan](pilot-collection-plan.md) | Early planning |
| [System flow diagram](diagrams/bcrs-system-flow.drawio) | Proposal diagram |
| [Pilot-data kickoff](pilot-kickoff-2026-09-20.md) | 2026-09-20 |
| [Detector baseline training](baseline-training.md) | Pilot 50-image baseline |
| [Mid-trimester check-in demo](demo-checkin-2026-10-08.md) | 2026-10-08 |
| [Handoff: barcode-first verdict](handoff.md) | 2026-10-28 |
| [Design specs](superpowers/specs/) and [implementation plans](superpowers/plans/) | 2026-10-27 to 2026-10-28 |

## History: experiments

Each record states its data, method and results at the time. The ones behind
the final models are marked **final**.

**Container detector**

- [Pilot50 YOLO26n baseline](experiments/pilot50-yolo26n-baseline.md)
- [C04 extension](experiments/container-c04-2026-10-07.md) (2026-10-07)
- [Product-list types and no-container frames](experiments/catalog-negatives-retrain-2026-10-27.md) (2026-10-27)
- [Grounding DINO labels](experiments/grounding-dino-yolo-retrain.md)
- [90°/270° copies](experiments/container-rot90-retrain-2026-11-02.md) (2026-11-02)
- [Synthetic multi-item scenes](experiments/container-multi-scenes-2026-11-03.md) (2026-11-03)
- [Extended detection metrics](experiments/detection-metrics-2026-11-05.md) (2026-11-05)
- [Per-box check and extra views](experiments/scanner-view-study-2026-11-06.md) (2026-11-06)
- [Real multi-item retrain and box check v3](experiments/balanced-retrain-2026-11-06.md) (2026-11-06), **final** detector and box check
- [Live-session phantom items](experiments/live-phantoms-2026-11-13.md) (2026-11-13)
- [Re-score of the deployed scanner](experiments/deployed-rescore-2026-11-13.md) (2026-11-13)
- [Hand class](experiments/hand-class-2026-11-14.md) (2026-11-14)
- [Console validation](experiments/console-validation-2026-10-08.md) (2026-10-08)

**BCRS mark**

- [Starter](experiments/deposit-mark-starter.md)
- [Close-ups](experiments/deposit-mark-closeups-2026-09-26.md) and [C04 follow-up](experiments/deposit-mark-c04-2026-09-26.md) (2026-09-26)
- [Drive intakes](experiments/new-drive-intake-2026-09-26.md) (2026-09-26) and [2026-10-01](experiments/drive-intake-2026-10-01.md)
- [October follow-up](experiments/deposit-mark-oct1-2026-10-01.md) (2026-10-01)
- [Baseline on the holdout](experiments/deposit-mark-baseline-2026-11-14.md) (2026-11-14)
- [Mark detector v4](experiments/deposit-mark-v4-2026-11-14.md) (2026-11-14), **final**
- [Mark at live-scan distance](experiments/mark-distance-2026-11-14.md) (2026-11-14)

**Barcode**

- [Barcode locator on ArTe-Lab](experiments/barcode-locator-artelab-2026-11-13.md) (2026-11-13)
- [Reader enlarge gate](experiments/barcode-reader-gate-2026-11-14.md) (2026-11-14), **final** reader setting

**Damage and shape**

- [Public bottle pilot (WaRP)](experiments/condition-public-2026-10-08.md) (2026-10-08), **final** bottle shape model
- [Portland State can pilot](experiments/psu-can-condition.md) (2026-10-29)
- [Condition baseline on team photos](experiments/condition-baseline-2026-11-14.md) (2026-11-14)
- [Damaged containers vs the readers](experiments/damaged-set-readers-2026-11-14.md) (2026-11-14)
- [Synthetic dents vs the readers](experiments/synthetic-dents-2026-11-14.md) (2026-11-14)
- [Can model with team damaged cans](experiments/can-condition-local-2026-11-22.md) (2026-11-22), **final** can shape model
- [Bottle model on the full WaRP set](experiments/warp-full-retrain-2026-11-25.md) (2026-11-25), not adopted

**Speed and deployment**

- [Smaller phone uploads](experiments/phone-upload-size-2026-11-02.md) (2026-11-02)
- [ONNX export and CPU thread limits](experiments/onnx-export-benchmark.md)
- [Fewer model calls and INT8](experiments/onnx-int8-and-call-count-2026-11-03.md) (2026-11-03)
