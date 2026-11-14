# AAI3001 BCRS Vision

INF3001 BCRS Vision is a computer-vision pre-screening system for Singapore's Beverage Container Return Scheme (BCRS). It is intended to help people handling many beverage containers identify obvious or likely return failures before travelling to, or occupying, a reverse vending machine.

The system does not replace the official BCRS acceptance process. It reports one of three outcomes for each detected container:

- **Likely eligible**: the visible evidence is consistent with the configured pre-screening rules.
- **Likely ineligible**: one or more visible conditions are inconsistent with those rules.
- **Manual check required**: the image does not contain enough reliable evidence for a decision.

## Problem scope

Official BCRS acceptance depends on the container material and volume, the BCRS Deposit Mark, an empty and uncrushed condition, and a barcode that can be scanned. Several of these properties cannot be confirmed reliably from an arbitrary RGB image. The project therefore focuses on visible pre-screening evidence and clearly communicates uncertainty.

The primary use case is batch screening for F&B outlets, hawker stalls, offices, event operators, cleaners, and other high-volume returners. Single-container scanning remains supported but is not the main design target.

## Proposed pipeline

```text
Image or video
    |
    v
Container detector
    |
    v
Individual container crops
    |
    v
Attribute classifier
    |
    v
Rule-based assessment
    |
    v
Likely eligible / likely ineligible / manual check required
```

The initial detector will locate plastic beverage bottles and metal beverage cans. The classifier will estimate visible attributes such as container type, deformation, label condition, Deposit Mark visibility, barcode visibility, and visible residual liquid. A transparent rule layer will convert those observations into a pre-screening result and explanation.

## Dataset strategy

The assessed dataset will be built around images collected and annotated by the project team in Singapore. Public datasets may supplement detector pretraining and hard-negative experiments, but they will not replace the BCRS-specific dataset or appear in the final held-out test set.

Data will be split by physical container and capture session. Frames or photographs of the same physical item must not appear across training, validation, and test sets.

See [Data strategy](docs/data-strategy.md) and [Annotation guide](docs/annotation-guide.md).

## Project components

- Data acquisition, curation, annotation, and quality review
- Object detection for individual containers in single-item and cluttered scenes
- Multi-label classification of visible container attributes
- Explainable rules with an explicit uncertain outcome
- Local and cloud inference paths
- A mobile-friendly interface for capture and result review
- Model-level and end-to-end evaluation

## Evaluation

Detection will be evaluated with precision, recall, IoU, and mAP. Attribute classification will use per-label precision, recall, F1 score, and confusion analysis. The complete system will also be measured for false acceptance, false rejection, uncertain-result rate, latency, throughput, and performance under occlusion, glare, deformation, and increasing batch size.

The final test set will remain untouched until model and threshold selection are complete.

## Repository guide

```text
configs/                 Dataset and experiment configuration
data/                    Dataset instructions; image data is not committed by default
docs/                    Scope, architecture, data, evaluation, and delivery plans
notebooks/               Exploration and early experiments
src/bcrs_vision/         Reusable application and inference code
tests/                   Automated tests
```

- [Project scope](docs/project-scope.md)
- [Approval abstract](docs/proposal/week-3-approval-abstract.md)
- [Editable system flow diagram](docs/diagrams/bcrs-system-flow.drawio)
- [System architecture](docs/architecture.md)
- [Data strategy](docs/data-strategy.md)
- [Annotation guide](docs/annotation-guide.md)
- [Pilot collection plan](docs/pilot-collection-plan.md)
- [Evaluation plan](docs/evaluation-plan.md)
- [Assessment alignment](docs/assessment-alignment.md)
- [Roadmap](docs/roadmap.md)
- [Open decisions](docs/open-decisions.md)
- [Baseline detector training](docs/baseline-training.md)
- [First detector experiment](docs/experiments/pilot50-yolo26n-baseline.md)
- [Local detector application](docs/detector-app.md)
- [Cloud deployment](docs/cloud-deployment.md)

## Data-tool quick start

The repository includes dependency-free tools for validating annotations, generating leakage-safe splits, reporting dataset balance, and exporting detector labels in YOLO format.

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e .
python -m unittest discover -s tests -v
bcrs-data validate data/examples/pilot-manifest.example.jsonl
bcrs-data stats data/examples/pilot-manifest.example.jsonl
bcrs-data inventory data/raw --output data/interim/pilot-intake.csv
```

To preview the annotation-to-assessment pipeline using local pilot files:

```powershell
bcrs-demo data/annotations/c01-originals-first-pass-unreviewed.jsonl --images-root data
```

Use `python` instead of `py` where that is the configured Python launcher. See [Dataset workflow](docs/dataset-workflow.md), [Local pilot preview](docs/local-pilot-demo.md), and [Contributing](CONTRIBUTING.md). The manifest-based demo requires local private image copies. The camera scanner includes the selected runtime checkpoints described below.

## Included scanner models

The repository includes the three active `best.pt` checkpoints and the required
YuNet face-filter asset. A fresh clone does not require copying these files from
another machine:

| Role | Checkpoint |
| --- | --- |
| Bottle/can detector | `runs/detect/mix25negreal-s-seed3003/weights/best.pt` |
| BCRS mark detector | `runs/detect/deposit-mark-v4-1280-seed3001/weights/best.pt` |
| Experimental intact/crushed shape classifier | `runs/condition/warp-mobilenet-v1/best.pt` |
| Face-proposal rejection | `src/bcrs_vision/models/face_detection_yunet_2023mar.onnx` |

Checksums and exact sizes are recorded in [the runtime model manifest](configs/runtime-models.json).
The earlier detector, `runs/detect/pilot50-yolo26n-seed3001/weights/best.pt`, stays in
Git as the starting point and comparison baseline; see
[the retrain note](docs/experiments/catalog-negatives-retrain-2026-10-27.md).
These selected files are intentionally tracked despite the general model/run
ignore rules. Raw images, downloaded datasets, caches, optimizer checkpoints and
unused training runs are not included. Model files retain their upstream model
and training-data licensing requirements; YuNet's MIT notice is in
`src/bcrs_vision/models/YUNET_LICENSE.txt`.

Install the inference dependencies with `python -m pip install -e '.[train]'`,
then follow [the scanner launch instructions](docs/detector-app.md). Use `--device
cpu` instead of `--device mps` on machines without Apple GPU support. The current
scanner uses one multi-container workflow, independent per-item checklists and
an experimental shape classifier; it does not verify empty contents or RVM
acceptance. Its remaining detection and small-print limitations are documented
in the scanner notes.

## Current status

The first 50-image annotation trial has been reviewed and reconciled. A frozen,
group-safe pilot split contains 30 training, 10 validation, and 10 test images,
and the reproducible detector-baseline command is now available. Additional
team samples will be incorporated into a new dataset version without changing
this first comparison point. See [Baseline detector training](docs/baseline-training.md).

## Team

- Chia Yixuan
- Ezra Teo Teck Yong
- Lam Jing Hai
- Lionel Lim Jin Rong
- Woo Han Cong Justin

## External references

- [NEA BCRS consumer guidance](https://www.nea.gov.sg/our-services/waste-management/beverage-container-return-scheme/for-consumers)
- [Ultralytics object-detection dataset format](https://docs.ultralytics.com/datasets/detect/)
- [TACO: Trash Annotations in Context](https://github.com/pedropro/TACO)
- [Open Images V7](https://storage.googleapis.com/openimages/web/index.html)

## Licensing

No project licence has been selected. Dataset-image licences, model licences, and third-party code licences must be reviewed before public release or commercial use.
