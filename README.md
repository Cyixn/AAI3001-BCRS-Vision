# AAI3001 BCRS Vision

BCRS Vision is a camera scanner that pre-screens beverage containers for
Singapore's Beverage Container Return Scheme (BCRS). Point a laptop webcam or
phone at one container or a table of them, and the scanner finds each bottle and
can, reads its barcode, looks for the BCRS Deposit Mark, and checks its shape.
Each item gets its own verdict, so people returning many containers can spot
likely failures before queuing at a reverse vending machine (RVM).

The scanner does not replace the official process. The RVM makes the acceptance
decision, and the scanner cannot tell whether a container is empty.

## What the scanner decides

Each detected container gets one of three verdicts:

| Verdict | When |
| --- | --- |
| **Accepted** | Its barcode is read and the BCRS mark is seen next to the barcode. |
| **Rejected** | The barcode is in the product list, but the camera clearly sees the other container type (a swapped label). |
| **Not accepted, try again** | Anything else: no barcode read yet, no mark next to it, the camera still unsure, or a listed product outside 150 ml to 3 L. |

The barcode does not have to be in the bundled product list. Damage alone does
not block acceptance; a damaged container fails only when the damage stops the
barcode or the mark from being read. Shape and damage scores are still shown on
each card, and can flag an item as needing a look. The rule is in
[`verdict.js`](src/bcrs_vision/detector_web/verdict.js).

## How it works

```text
Camera frame or photo
  -> container detector (bottles, cans) + face filter + box check
  -> per-item tracking (ID and colour per container)
  -> close-up crop of each item, sent to:
       barcode reader (ZXing / OpenCV)
       BCRS mark detector
       shape classifier (intact / crushed)
  -> per-item checklist and verdict
  -> batch summary and JSON export
```

See [System architecture](docs/architecture.md) for each stage.

## Models

All checkpoints the scanner needs are in Git. Paths, sizes and SHA-256 hashes
are in [`configs/runtime-models.json`](configs/runtime-models.json).

| Role | Checkpoint | Record |
| --- | --- | --- |
| Container detector (YOLO, live and still) | `runs/detect/mix25negreal-s-seed3003/weights/best.pt` | [balanced retrain](docs/experiments/balanced-retrain-2026-11-06.md) |
| Box check (bottle / can / other) | `runs/box_type/box-type-v3-detboxes/seed3002/best.pt` | [balanced retrain](docs/experiments/balanced-retrain-2026-11-06.md) |
| BCRS mark detector (YOLO) | `runs/detect/deposit-mark-v4-1280-seed3001/weights/best.pt` | [mark v4](docs/experiments/deposit-mark-v4-2026-11-14.md) |
| Bottle shape (MobileNetV3, WaRP) | `runs/condition/warp-mobilenet-v2/best.pt` | [public bottle pilot](docs/experiments/condition-public-2026-10-08.md) |
| Can shape (MobileNetV3, Portland State + team cans) | `runs/condition/psu-can-local-v2/best.pt` | [can retrain](docs/experiments/can-condition-local-2026-11-22.md) |
| Face filter (YuNet) | `src/bcrs_vision/models/face_detection_yunet_2023mar.onnx` | MIT, see `YUNET_LICENSE.txt` |

The bottle and can shape models share one frozen backbone.
`scripts/merge_condition_models.py` combines them into
`runs/condition/shape-shared-v2/best.pt`, which gives the same scores with one
backbone pass. The scanner uses the merged file when it exists, and otherwise
loads the two files separately. A bottle model trained on the full WaRP set was
tried and not adopted; see [the full-WaRP retrain](docs/experiments/warp-full-retrain-2026-11-25.md).

Older checkpoints kept in Git for comparison: `pilot50-yolo26n-seed3001` (first
detector), `drive-v2-negatives-seed3002`, `deposit-mark-oct1-v3-960` and
`warp-mobilenet-v1`.

## Run it

Windows, from the repository root:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[train]"
python -m bcrs_vision.detector_app --device 0 --port 8768
```

Open <http://127.0.0.1:8768/>. Use `--device cpu` without an NVIDIA GPU, or
`--device mps` on Apple Silicon. The full option list and the scanner's
behaviour are in [the scanner guide](docs/detector-app.md).

The hosted version runs the same server on a CPU Hugging Face Space with ONNX
Runtime, so phones can use it over HTTPS. See [Cloud deployment](docs/cloud-deployment.md).

Run the tests with:

```powershell
python -m unittest discover -s tests
node --test tests/*.js
```

Other command-line tools installed with the package: `bcrs-data` (validate
annotations, leakage-safe splits, YOLO export), `bcrs-annotate` and
`bcrs-mark-review` (labelling workbenches), and `bcrs-train`. See
[Dataset workflow](docs/dataset-workflow.md) and [Annotation guide](docs/annotation-guide.md).

## Known limits

- **Damage.** The shape models learned public "flattened" vs "intact" images.
  On team photos the bottle model caught none of 9 damaged bottles, and the can
  model is unreliable on new cans
  ([condition baseline](docs/experiments/condition-baseline-2026-11-14.md),
  [can retrain](docs/experiments/can-condition-local-2026-11-22.md)). This is
  why damage no longer decides the verdict.
- **Small print.** Barcodes and marks need enough pixels and focus. Distant or
  blurred items stay at "try again".
- **Crowded scenes.** Tracking follows geometry, not identity. Touching or
  crossing containers can swap or split IDs.
- **Any readable barcode counts.** Because the product list is optional, a
  non-beverage barcode next to a detected mark would be accepted.
- **Emptiness and volume** cannot be confirmed from an RGB image. Volume is only
  checked for barcodes in the product list.

## Documentation

[docs/README.md](docs/README.md) lists every document and marks which describe
the final system and which are dated history (plans, experiments, check-ins).

## Team

- Chia Yixuan
- Ezra Teo Teck Yong
- Lam Jing Hai
- Lionel Lim Jin Rong
- Woo Han Cong Justin

## Data and licensing

No project licence has been selected. Raw images, downloaded datasets and
unused training runs are not committed.

- WaRP-C bottle crops are CC0.
- No licence was found for the Portland State recycling dataset, and the can
  shape model also uses private team photos. `psu-can-local-v2` and anything
  merged from it should not be redistributed until that is cleared.
- Ultralytics (YOLO) is AGPL-3.0.

## External references

- [NEA BCRS consumer guidance](https://www.nea.gov.sg/our-services/waste-management/beverage-container-return-scheme/for-consumers)
- [Ultralytics object-detection dataset format](https://docs.ultralytics.com/datasets/detect/)
- [WaRP: Waste Recycling Plant dataset](https://github.com/AIRI-Institute/WaRP)
- [Portland State recycling dataset](https://web.cecs.pdx.edu/~singh/rcyc-web/dataset.html)
