# Detection metrics reference (Ultralytics 8.4.160, YOLO26)

Version pinned in `pyproject.toml:13` (`ultralytics==8.4.160`). Installed copy read for this note:
`.venv/Lib/site-packages/ultralytics/` (abbreviated `UL/` below). The repo's own `Ultralytics/` folder only holds `settings.json`, no source.
Behaviour marked "(checked)" was run against `weights/yolo26n.pt`.

## 1. What `model.val()` reports

**TP/FP matching (per IoU threshold).** `match_predictions` (`UL/engine/validator.py:309-346`) builds a `(detections x 10)` boolean matrix for IoU 0.50, 0.55 ... 0.95 (`UL/models/yolo/detect/val.py:61`). Class must match (`:326-327`). For each threshold, pairs with IoU >= threshold are sorted by IoU descending and de-duplicated on both sides, so matching is greedy and one-to-one (`:338-345`). A prediction that is not matched is a FP at that threshold; an unmatched label is a FN. `_process_batch` calls it (`val.py:377-391`).

**AP, P, R, F1** come from `ap_per_class` (`UL/utils/metrics.py:794-889`):
- Predictions are sorted by confidence (`:836-837`). Per class, cumulative TP/FP give recall `tpc/n_labels` (`:861`) and precision `tpc/(tpc+fpc)` (`:866`). The P and R curves use only column 0, i.e. IoU 0.5 (`:862`, `:866`), sampled on 1000 confidence points `linspace(0,1,1000)` (`:844`).
- AP per IoU = area under the precision envelope, 101-point COCO interpolation (`compute_ap`, `:762-792`). `ap` has shape `(nc, 10)` (`:847`).
- F1 curve = `2PR/(P+R+eps)` per class (`:877`).
- **Reported P and R are taken at one confidence for all classes: the argmax of the class-averaged F1 curve, smoothed with a box filter of fraction 0.1** (`:885-886`: `i = smooth(f1_curve.mean(0), 0.1).argmax()`). Per-class `p`, `r`, `f1` are those curve values at that shared index. It is the max *mean* F1 point, not each class's own best point.
- Rounded counts at that point: `tp = round(r*nt)`, `fp = round(tp/p - tp)` (`:887-888`). `DetMetrics.process` throws these away (`[2:]` slice, `:1153-1165` region), so recompute them (see section 5).

**Aggregates** (`Metric`, `UL/utils/metrics.py:892-1010`): `mp`/`mr` = mean of per-class `p`/`r` (`:949-964`); `map50` = mean of `all_ap[:,0]` (`:967`); `map` (mAP50-95) = mean of all of `all_ap` (`:985`); `ap50` and `ap` give per-class values (`:931`, `:940`). `DetMetrics.results_dict` / `mean_results` return `[mp, mr, map50, map]` (`:1194`, keys at `~:1180`). mAP is not tied to the P/R confidence; it integrates the full curve.

**Per-class F1 is available.** `metrics.box.f1` is shape `(nc,)` (`:894-898`, set in `update`, `:1014-1036`). Full curves are `metrics.box.f1_curve`, `p_curve`, `r_curve` (each `(nc,1000)`), `px` (the confidence axis), `prec_values`; `metrics.curves_results` bundles them (`:1053-1060`). `DetMetrics.summary()` returns per-class `Box-P`, `Box-R`, `Box-F1`, mAP50, mAP75, mAP50-95 (`:1234-1262`). The docs guide confirms `box.f1` and `ap_class_index` usage (https://docs.ultralytics.com/guides/yolo-performance-metrics/, user comments, not official API text).

**Defaults.** `conf` is None in `UL/cfg/default.yaml:55` ("predict=0.25, val=0.001"); the validator sets 0.001 when None (`UL/engine/validator.py:139-140`). `iou: 0.7` (`default.yaml:56`) is the NMS IoU, not the matching IoU. P/R matching is at IoU 0.5 (see above). `max_det: 300` (`default.yaml:57`).
Gotcha: because val runs at conf 0.001, the P/R reported are *not* at conf 0.25; they are at the max-mean-F1 confidence, which you can read from `px` (section 5).

**Per-image counts.** `Metric.update_image_metrics` (`:1062-1095`) stores per-image `tp/fp/fn/precision/recall/f1` at IoU 0.5, using *all* predictions kept at conf 0.001 (so FP is inflated), in `metrics.box.image_metrics`.

**Confusion matrix with TP/FP/FN.** `ConfusionMatrix` (`UL/utils/metrics.py:338`) is built in the validator (`val.py:149`) and attached as `metrics.confusion_matrix` (`val.py:293`). It is filled only when `plots=True` (`val.py:261-262`).
- Operating point: `conf = 0.25` unless you pass `conf=` to val (`val.py:54-55`; captured before the validator replaces None with 0.001), and `iou_thres = 0.45` (default of `process_batch`, `metrics.py:408-409`; `val.py:262` does not override it). Matching uses `iou > iou_thres` (`:450`), greedy by IoU, one-to-one (`:451-458`).
- Layout: `(nc+1, nc+1)`, `matrix[pred, true]`; last row/col = background (`:353-358`, `:462-478`). Unmatched label -> `matrix[nc, gt]` (FN). Unmatched detection -> `matrix[pred, nc]` (FP). Matched with wrong class -> `matrix[pred, gt]` (counts as both a FP of the pred class and a FN of the gt class).
- `tp_fp()` (`:484-494`): `tp = diagonal`, `fp = row_sum - tp`, background entry dropped. FN per class = `matrix.sum(0) - diagonal` (the code comment at `:491` says so).
- Note this is a different operating point (conf 0.25, IoU 0.45) from the P/R above (max-F1 conf, IoU 0.5). Don't mix them.

## 2. YOLO26 and NMS

- **Two heads are trained.** `Detect.__init__` builds `cv2/cv3` (one-to-many) and, if `end2end`, deep copies `one2one_cv2/cv3` (`UL/nn/modules/head.py:140-142`). `yolo26.yaml` has `end2end: True` (`UL/cfg/models/26/yolo26.yaml:9`). Both are trained (`head.py:183-189`); the docs say "Both heads are trained regardless of which one you use at inference" (https://docs.ultralytics.com/models/yolo26/).
- **Which head runs at inference** is the `Detect.end2end` property (`head.py:154-166`): one-to-one if `_end2end` is set, else one-to-many. In the one-to-one case `forward` applies a top-k `postprocess` giving `(N, max_det, 6)` rows `[x1,y1,x2,y2,conf,cls]` (`head.py:190-193`, `:238-253`).
- **The user-facing flag is `nms`** (not `end2end`). `default.yaml:61`: "None: external NMS (default); True: embed NMS on export; False: NMS-free head if available". Val and predict pass `end2end=self.args.nms is False` to `AutoBackend` (`UL/engine/validator.py:190`, `UL/engine/predictor.py:440`), which sets `model.end2end` before fusion (`UL/nn/backends/pytorch.py:57-58`), and fusion deletes the unused head (`head.py:277-282`).
  - `nms=None` (default) -> `end2end=False` -> one-to-many head + NMS.
  - `nms=False` -> one-to-one head, NMS-free.
  - Checked: override None/False gives output `(1, 84, 8400)` (raw, needs NMS); `True` gives `(1, 300, 6)`.
  - So **default `model.val()` and `model.predict()` on YOLO26 DO use NMS.** The docs agree: "Default: Prediction, validation, and export use the one-to-many head, and Ultralytics applies NMS"; `nms=False` for NMS-free (https://docs.ultralytics.com/models/yolo26/).
  - The `end2end` kwarg is deprecated and mapped to `nms` (`UL/cfg/__init__.py:588-594`). During training-time validation the same rule applies (`validator.py:161-163`), so epoch metrics use the NMS path by default.
- **What `iou` does.**
  - NMS path (`nms` unset): `non_max_suppression(preds, conf, iou, ..., multi_label=True, agnostic=single_cls or agnostic_nms, max_det, end2end=False)` (`val.py:165-175`), IoU threshold 0.7 by default for val; predict uses the same call (`UL/models/yolo/detect/predict.py:54-65`).
  - End-to-end path (`nms=False`): `nms.py:66-75` returns early; it only keeps rows with `conf > conf_thres` (and optional `classes`) and truncates to `max_det`. **`iou` is ignored.** `agnostic_nms` and `max_det` instead feed the head's top-k (`val.py:135-136`, `head.py:255-275`).
- **The head choice sticks to the model object (checked 2026-11-04).** After one `predict(nms=False)`
  call, later calls on the same `YOLO` object that leave `nms` unset still use the NMS-free head
  (mix25-neg seed 3001, 20 multi scenes, conf 0.30: fresh default 120 boxes; default after an
  `nms=False` call 106, the same as `nms=False`). Use a separate `YOLO(...)` object per mode.
- Export: `nms=True` embeds NMS but is forced off for end2end models (`UL/engine/exporter.py:791-792`).

## 3. Dice and Tversky

**Dice** (Milletari et al., V-Net, 2016, https://arxiv.org/abs/1606.04797, section 3): `D = 2 sum(p_i g_i) / (sum p_i^2 + sum g_i^2)` over voxels, used as a loss to maximise. The set form (Salehi et al., Eq. 1): `D(P,G) = 2|P∩G| / (|P|+|G|)`.

**Tversky** (Salehi, Erdogmus, Gholipour 2017, https://arxiv.org/abs/1706.05721, Eq. 2-3): `S(P,G;α,β) = |P∩G| / (|P∩G| + α|P\G| + β|G\P|)`. The paper states "α and β control the magnitude of penalties for FPs and FNs, respectively". `P\G` is predicted-but-not-true, i.e. FP; `G\P` is missed, i.e. FN. In Eq. 3 the loss is `T(α,β) = sum p0g0 / (sum p0g0 + α sum p0g1 + β sum p1g0)`, where `p0g1` is a lesion prediction on a non-lesion voxel (FP) and `p1g0` is a missed lesion (FN). The paper writes the loss as this ratio and optimises it; the usual minimised form is `1 - TI` (my restatement, not their wording).
- **α = FP weight, β = FN weight.** α=β=0.5 reduces to Dice = F1; α=β=1 gives Tanimoto/Jaccard; α+β=1 gives the F-beta family; larger β favours recall (paper, text after Eq. 5).
- Paper's experiments: α=0.5..0.1 with β=1-α; best results at **β=0.7 (α=0.3)** and above (Table 1 and Results text). That is what the common "α=0.3, β=0.7" refers to: 0.3 on FP, 0.7 on FN. Some libraries swap the letters, so always check which term carries which weight.

**Translating to boxes.**
- (a) Per matched pair, treat boxes as pixel sets: `|A|+|B| = |A∪B| + |A∩B|`, so `Dice = 2|A∩B| / (|A∪B|+|A∩B|) = 2·IoU / (1+IoU)`. Example: IoU 0.5 -> Dice 0.667; IoU 0.7 -> 0.824.
- (b) Over detection counts at a fixed operating point (conf, IoU), with TP/FP/FN as above: `Dice = 2TP / (2TP + FP + FN) = F1` (Salehi states Dice at α=β=0.5 equals F1). Count-level Tversky: `TI = TP / (TP + α·FP + β·FN)`, so with β>α, misses cost more than false alarms. Dice/F1 here is a count metric, not box overlap quality; combine with (a) if you also want localisation.

## 4. Which numbers to quote

| Want | Use | Operating point |
|---|---|---|
| Ranking models | mAP50, mAP50-95 | full curve, no single conf |
| Headline P, R, F1 | `box.p/r/f1` | max mean-F1 conf, IoU 0.5 |
| P/R at a deployment conf | recompute from preds or `ConfusionMatrix` | your conf, IoU 0.45 (CM) |
| TP/FP/FN counts | `confusion_matrix` | conf 0.25 (or `conf=`), IoU 0.45 |

## 5. How to call it (8.4.160)

```python
import numpy as np
from ultralytics import YOLO
from ultralytics.utils.metrics import smooth

model = YOLO("weights/detect/best.pt")        # your 2-class model

# Default: one-to-many head + NMS (iou=0.7). For NMS-free use nms=False.
m = model.val(data="data.yaml", split="val", conf=0.001, iou=0.7, plots=True)   # nms unset
# m_e2e = model.val(data="data.yaml", nms=False)    # one-to-one head, NMS-free; iou ignored

b = m.box
names = m.names
# Per-class: arrays aligned with b.ap_class_index
for k, c in enumerate(b.ap_class_index):
    print(names[c], "P", b.p[k], "R", b.r[k], "F1", b.f1[k], "AP50", b.ap50[k], "AP50-95", b.ap[k])
print("mean", b.mp, b.mr, b.map50, b.map)           # == m.mean_results()
print(m.summary())                                   # list of dicts: Box-P/R/F1, mAP50, mAP75, mAP50-95

# The confidence at which P/R/F1 were taken (shared by all classes)
i = smooth(b.f1_curve.mean(0), 0.1).argmax()
print("P/R reported at conf =", b.px[i])

# Per-class TP/FP/FN at that point (IoU 0.5)
nt = m.nt_per_class[b.ap_class_index]
tp = (b.r * nt).round(); fp = (tp / (b.p + 1e-16) - tp).round(); fn = nt - tp

# Confusion-matrix counts at conf=0.25, IoU=0.45 (needs plots=True; pass conf= to change)
cm = m.confusion_matrix
tp_cm, fp_cm = cm.tp_fp()                            # per class, background dropped
fn_cm = cm.matrix.sum(0)[:-1] - cm.matrix.diagonal()[:-1]

# Dice at counts level (== F1) and Tversky (alpha on FP, beta on FN, Salehi 2017)
dice = 2 * tp / (2 * tp + fp + fn)
alpha, beta = 0.3, 0.7
tversky = tp / (tp + alpha * fp + beta * fn)

# Predict with / without NMS
r1 = model.predict("img.jpg", conf=0.25, iou=0.7)               # NMS (default)
r2 = model.predict("img.jpg", conf=0.25, nms=False)             # NMS-free, iou ignored
r3 = model.predict("img.jpg", conf=0.25, iou=0.5, agnostic_nms=True)  # NMS, class-agnostic
```

Per-box Dice from IoU: `dice = 2 * iou / (1 + iou)`.

Untested caveats: the snippet above was written from source reading; only the head-selection behaviour (section 2) was executed.
