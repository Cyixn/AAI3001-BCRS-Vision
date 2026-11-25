# BCRS Vision project approval abstract

> **History.** This is a dated planning record, kept as written. For the final system see [System architecture](../architecture.md) and the [documentation index](../README.md).

## Project title

Vision-based pre-screening of beverage containers for Singapore's Beverage Container Return Scheme

## Team

- Chia Yixuan
- Ezra Teo Teck Yong
- Lam Jing Hai
- Lionel Lim Jin Rong
- Woo Han Cong Justin

## Abstract

Singapore's Beverage Container Return Scheme requires eligible plastic and metal beverage containers to be presented individually at an official return point. People handling large batches may only discover unsuitable containers while using the machine, increasing handling time and slowing the return process.

This project proposes a phone-based computer-vision system that pre-screens one or more beverage containers from an image or short video. An object detector will locate plastic bottles and metal cans. Each detected container will then be assessed by an image-classification model for visible attributes including deformation, label condition, BCRS Deposit Mark visibility, barcode visibility, and visible residual liquid. A rule-based assessment layer will combine the model outputs and report each item as likely eligible, likely ineligible, or requiring manual inspection, together with the visible reasons for that result.

The project will use a team-collected and annotated Singapore BCRS dataset, supplemented by selected public detection data where licensing permits. Evaluation will cover detection performance, attribute classification, false acceptance and rejection, uncertainty, crowded scenes, and inference speed. The system will provide local and cloud inference paths through a mobile-friendly web application.

The proposed system is a pre-screening aid. It will not claim to reproduce the official return machine's barcode registry, physical checks, or final acceptance decision.

## Approval scope

The minimum approved scope requested is:

1. Detection of plastic beverage bottles and metal beverage cans in single-item and batch scenes.
2. Image classification of defined visible BCRS-related attributes.
3. Explainable three-outcome pre-screening with an explicit uncertain result.
4. Team acquisition and annotation of a Singapore-specific dataset.
5. A deployed mobile-friendly interface backed by documented local inference.

## Block diagram

The editable submission diagram is stored at [BCRS system flow](../diagrams/bcrs-system-flow.drawio).
