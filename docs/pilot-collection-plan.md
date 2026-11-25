# Pilot dataset collection plan

> **History.** This is a dated planning record, kept as written. For the final system see [System architecture](architecture.md) and the [documentation index](README.md).

## Objective

Collect enough varied data to test the annotation definitions and train a deliberately small detector baseline. The pilot is a quality-control exercise, not the final dataset.

## Target

- 30 to 50 distinct physical containers across the five team members
- both BCRS-marked and unmarked containers
- both plastic beverage bottles and metal beverage cans
- 250 to 400 total images
- at least 500 annotated object instances after batch scenes are included

## Container allocation

Each team member should initially contribute 6 to 10 physical containers. Avoid collecting only one brand, size, or drink category.

Where possible, include:

- water, soft drink, juice, dairy, and alcoholic beverage packaging
- small, medium, and large eligible sizes
- clear and coloured plastic
- aluminium and steel cans
- different label materials and Deposit Mark placements

## Container identification

Assign each physical item an ID before photography:

```text
C01-001
C01-002
C02-001
```

The first number identifies the collector. The second identifies the physical container. Do not reuse an ID for another physical item of the same product.

Assign every collection session an ID:

```text
C01-S01
```

Record the capture date separately. A session describes one continuous camera/place/background/lighting setup, not the Drive folder or upload batch.

## Required captures

For each intact container, capture:

1. front or main-label view
2. Deposit Mark view, where present
3. barcode view
4. opposite side
5. oblique view
6. one view under less favourable lighting or background conditions

Do not generate every possible condition from every container. Allocate staged conditions across the pilot so the team still retains intact examples.

## Batch scenes

Create batch images containing approximately:

- 3 to 5 containers with little overlap
- 6 to 10 containers with moderate overlap
- mixed cans and bottles
- marked and unmarked containers together
- at least one difficult background

Record every physical container ID present in the scene.

## Condition coverage

The combined pilot should include:

- intact containers
- lightly dented or bent containers
- severely crushed containers
- intact, damaged, and missing labels
- clear, degraded, hidden, and absent barcode evidence
- visible, hidden, and absent Deposit Mark evidence
- transparent bottles with and without visible residual liquid
- opaque containers marked `cannot_determine` for liquid evidence
- partial occlusion, heavy occlusion, blur, glare, and truncation

Only create damaged examples after confirming that no sharp edges, pressurised containers, or unsafe handling are involved.

## Capture rules

- Use the original camera image rather than screenshots or social-media copies.
- Keep the highest practical resolution.
- Disable beauty filters, portrait blur, and automatic watermarks.
- Avoid identifiable faces, vehicle plates, addresses, and private documents.
- Preserve raw images unchanged.
- Do not rename files destructively; record the original filename in the manifest.
- Do not extract dense video frames for the pilot.

## Pilot review

After collection:

1. Select a shared subset containing at least 50 container instances.
2. Have two members annotate it independently.
3. Compare boxes and attribute labels.
4. Record every disagreement.
5. Revise the annotation guide with concrete boundary examples.
6. Re-annotate the shared subset before scaling collection.

The full collection begins only after the team can apply the definitions consistently.
