# System architecture

## Overview

The system separates perception from the final assessment so that each prediction can be inspected and evaluated.

```text
Mobile capture or uploaded media
                |
                v
        Input quality checks
                |
                v
       Container object detector
                |
                v
       Per-container image crops
                |
                v
       Multi-label attribute model
                |
                v
      Calibrated attribute scores
                |
                v
         Versioned rule engine
                |
                v
 Result API: status, reasons, confidence, boxes
                |
                v
        Mobile-friendly interface
```

## Detector baseline

A YOLO-family detector is the proposed first baseline. YOLO is a single-stage object detector: one forward pass predicts object locations, classes, and confidence scores. A pretrained model can already recognise broad visual patterns, then be fine-tuned on project annotations for `plastic_bottle` and `metal_can`.

YOLO is suitable for the baseline because it supports images and video, real-time inference, custom datasets, validation metrics, and export to deployment formats. It is not the final research contribution by itself.

The detector work should include:

- a frozen pretrained baseline
- fine-tuning on team-collected data
- comparison with hybrid public and team data
- performance by batch size and overlap
- at least one alternative detector or justified ablation if time permits

## Attribute classifier

Each detected crop will be passed to a PyTorch image classifier. Most outputs are independent or partially independent attributes, so a multi-label design is preferred over a single combined class.

Possible heads include:

- container type
- Deposit Mark visibility
- barcode visibility
- deformation severity
- label condition
- liquid evidence

Categorical heads may use softmax cross-entropy. Independent binary attributes may use sigmoid outputs with binary cross-entropy. Class weighting or focal loss should be evaluated if the pilot reveals substantial imbalance.

## Assessment engine

The assessment engine receives calibrated model scores and applies versioned rules. It must retain the evidence behind every output.

Illustrative logic:

```text
if required evidence is unclear:
    manual check
else if severe deformation or visible liquid is detected:
    likely ineligible
else if Deposit Mark or barcode is not detected:
    likely ineligible
else:
    likely eligible
```

The final rules must follow the agreed annotation definitions and current official guidance. Thresholds must be selected on validation data rather than chosen from the test results.

## Interface

The interface should support:

- image upload and phone-camera capture
- overlaid boxes and container identifiers
- batch totals by assessment outcome
- per-container reasons and confidence
- a clear warning that results are pre-screening estimates
- manual correction or feedback during controlled evaluation

The recommended initial client is a progressive web application. A mobile web client can use phone cameras, run across the team's different devices, connect directly to a hosted API, and be demonstrated without app-store distribution. Native Android development is only justified later if on-device inference or operating-system integration becomes a measured requirement.

## Deployment path

The intended academic deployment has two forms:

1. local inference for reproducibility and fallback demonstrations
2. cloud-hosted inference exposed through an API for the mobile interface

Exported formats such as ONNX may be evaluated for speed and portability. A recorded demonstration will be maintained as a fallback for the live assessment.

The current hardware plan is to train on the available desktop GPU and run reproducibility checks on team laptops. Cloud resources are needed for the deployed inference service, not for the initial training workflow.

## Model and code licensing

Ultralytics' current package and model distribution use AGPL-3.0 with a separate enterprise licence option. The team must decide whether an open-source academic implementation is acceptable before making Ultralytics a committed application dependency. Model choice will remain replaceable behind an inference interface until that decision is recorded.
