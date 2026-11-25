---
title: BCRS Vision Scanner
emoji: ♻️
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
short_description: Pre-screens beverage containers for Singapore's BCRS
---

# BCRS Vision scanner

Hosted CPU build of the AAI3001 BCRS Vision scanner. Open the Space on a phone
or laptop, connect the camera, and hold beverage containers in view, or open
photos instead.

Each container is marked Accepted when its barcode is read and the BCRS
Deposit Mark is seen next to it. Results are a visual pre-screen only. They do
not confirm acceptance by a reverse vending machine. Uploaded frames are processed in memory and are not
stored by the application.

Source, training records and model notes: the AAI3001 BCRS Vision GitHub
repository (`docs/cloud-deployment.md`).
