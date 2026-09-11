# Annotation guide

## Purpose

This guide defines labels for the pilot dataset. Definitions must remain stable within an annotation version. If a definition changes, affected annotations must be reviewed or migrated.

## Annotation unit

Draw one tight bounding box around each visible beverage container. Include the cap and the full visible body. Estimate the complete object boundary when part of the container is occluded, but mark the occlusion level.

Do not label cups, cartons, pouches, glass bottles, food jars, or non-beverage packaging as target containers. Retain selected images containing these objects as negative or confusion cases.

## Detection classes

### `plastic_bottle`

A rigid or semi-rigid plastic container manufactured for a pre-packaged beverage.

### `metal_can`

An aluminium or steel can manufactured for a pre-packaged beverage.

## Visibility attributes

Visibility labels describe evidence in the current crop. They do not describe what might exist on a hidden side of the container.

### `deposit_mark_visibility`

- `visible`: a BCRS Deposit Mark can be positively identified
- `not_detected`: no mark can be identified in the visible area
- `unclear`: blur, glare, distance, damage, or occlusion prevents a reliable judgement

### `barcode_visibility`

- `clear`: the full barcode region is visible with distinct bars
- `degraded`: the barcode is partly hidden, distorted, damaged, blurred, or affected by glare
- `not_detected`: no barcode is identified in the visible area
- `unclear`: image quality prevents a reliable judgement

`clear` does not mean that the barcode has been decoded or confirmed against the official registry.

### `label_condition`

- `intact`: the visible label is attached and does not show material damage
- `damaged`: the label is torn, peeled, heavily wrinkled, or defaced
- `missing`: the container is visibly missing its expected label
- `not_visible`: the relevant label area is outside the view or occluded
- `unclear`: image quality prevents a reliable judgement

## Condition attributes

### `deformation`

- `intact`: no meaningful crushing, collapse, or deep dent is visible
- `light`: small dents or bending are present, but the main body and label region retain their form
- `severe`: the body is crushed, collapsed, folded, or distorted enough to threaten handling or barcode scanning
- `unclear`: the condition cannot be judged reliably

The pilot must include reference images for the boundary between `light` and `severe` before bulk annotation begins.

### `liquid_evidence`

- `none_visible`: no residual liquid is visible in a transparent region
- `visible`: residual liquid can be seen
- `cannot_determine`: the material, viewpoint, lighting, or occlusion prevents observation

Do not use `none_visible` as proof that an opaque or partially hidden container is empty.

## Scene attributes

### `occlusion`

- `none`: at least 90% of the object is visible
- `partial`: 50% to 90% is visible
- `heavy`: less than 50% is visible

### `truncation`

- `false`: the full object boundary is inside the image
- `true`: part of the object extends beyond the image boundary

## Assessment labels

The system-level assessment should normally be derived from reviewed attributes rather than assigned as an unexplained visual class.

- `likely_eligible`: required visible evidence is present and no visible failure is detected
- `likely_ineligible`: at least one configured visible failure is detected
- `manual_check`: one or more required attributes are unclear, hidden, or outside the reliable scope of RGB vision

Store the rule version and reason codes with every derived assessment.

Suggested reason codes:

```text
deposit_mark_not_detected
barcode_not_detected
barcode_degraded
severe_deformation
label_missing_or_damaged
visible_liquid
unsupported_container_type
insufficient_visual_evidence
```

## RVM outcome labels

Where practical, capture a separate real-world result after imaging:

- `accepted`
- `rejected`
- `not_tested`

Record the machine-displayed rejection reason when available. Do not overwrite visual attributes to make them agree with the RVM result. The difference between pre-screening output and actual outcome is an evaluation result.

## Review procedure

1. Annotate the pilot independently.
2. Compare bounding boxes and categorical labels.
3. Discuss disagreements without seeing the model's prediction.
4. Add boundary examples to this guide.
5. Re-annotate the pilot after definitions stabilise.
6. Version the annotation guide and dataset together.
