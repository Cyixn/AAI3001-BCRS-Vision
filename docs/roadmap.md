# Project roadmap

> **History.** This is a dated planning record, kept as written. For the final system see [System architecture](architecture.md) and the [documentation index](README.md).

## Verified module milestones

- Week 2: team formation through xSITe Groups
- Week 3: compulsory abstract submission through xSITe Dropbox, including a project block diagram or flowchart for approval
- Week 6: live-demo hurdle check-in with slides
- Week 8: optional extended approval point if needed
- Week 13: GitHub repository, digital poster, and live demo

The source briefing states teaching-week deadlines but does not provide calendar dates or submission times. Those must be verified in xSITe.

## Phase 1: definition and pilot

- confirm project scope with the team
- produce the approval abstract and block diagram
- collect a small, deliberately varied pilot dataset
- annotate the pilot independently with two reviewers
- refine attribute definitions and scope
- record public-dataset and model licensing decisions

Exit condition: the team can label the pilot consistently and explain exactly what the system will and will not predict.

## Phase 2: reproducible baselines

- create deterministic train, validation, and test splits
- train a container-detector baseline
- train an attribute-classification baseline
- establish evaluation scripts and experiment records
- document common failure cases

Exit condition: another team member can reproduce the baseline results from the repository instructions.

## Phase 3: integrated application

- connect detector crops to the attribute classifier
- implement the versioned assessment rules
- expose inference through a documented API
- build the mobile-friendly capture and results interface
- add local deployment and demonstration scripts

Exit condition: one image can move through the full pipeline and produce inspectable results.

## Phase 4: refinement and experiments

- expand and balance the dataset
- compare public-only, own-data-only, and hybrid training
- tune augmentation, loss, and thresholds on validation data
- analyse performance across robustness slices
- optimise and deploy the selected models

Exit condition: the model choice and thresholds are supported by controlled experiments.

## Phase 5: assessment delivery

- freeze the release configuration
- run the untouched test set once for final reporting
- complete the A4 poster and short presentation
- prepare the five-minute live demonstration
- record a backup demonstration video
- audit repository reproducibility, attributions, and required declarations
- rehearse likely technical and limitations questions

Exit condition: the complete project can be demonstrated locally even if the network or cloud service fails.
