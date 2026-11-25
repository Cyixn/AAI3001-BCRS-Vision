# Project decisions and outstanding information

> **History.** This is a dated planning record, kept as written. For the final system see [System architecture](architecture.md) and the [documentation index](README.md).

## Confirmed context

- The lecturers indicated that the combined object-detection, image-classification, hosted-inference, and phone-capture concept was feasible for the module project.
- The team has five laptops and five phones.
- An NVIDIA RTX 4070 Ti SUPER desktop is available for training, and a second desktop GPU may also be available.
- The initial training workflow will use local hardware rather than depend on cloud notebooks.
- A progressive web application is the recommended initial interface.
- The school assessment takes priority. Possible external commercialisation remains a future consideration.
- The project will keep the detector replaceable so that an academic YOLO baseline does not permanently determine later licensing choices.
- The team expects to obtain 30 to 50 distinct containers for the pilot collection.
- The confirmed team members are Chia Yixuan, Ezra Teo Teck Yong, Lam Jing Hai, Lionel Lim Jin Rong, and Woo Han Cong Justin.

## Verified submission milestones

- Week 3: compulsory abstract with a project block diagram or flowchart
- Week 6: live-demo hurdle check-in with slides
- Week 8: optional extended approval point if required
- Week 13: GitHub repository, poster, and live demo

The exact Week 3 calendar deadline and submission time are not stated in the available project briefing.

## Required before pilot collection

- Choose a simple method for assigning physical `container_id` and `session_id` values.
- Confirm which phones or cameras are available.
- Nominate two people to label the same pilot subset independently.
- Agree whether deliberately crushed containers may be created safely for the dataset.

## Required before model implementation

- Select the detector package after reviewing licensing and course expectations.
- Decide whether the classifier will use one shared backbone with multiple heads or separate models for difficult attributes.
- Choose the annotation tool and export format.
- Confirm available training compute, including personal GPU, lab hardware, or cloud notebooks.

## Required before application implementation

- Confirm whether the first demo must process live camera video or whether phone image capture is sufficient.
- Choose a cloud host that meets cost and runtime constraints.
- Define how long uploaded images may be retained.

## Required before public release

- Confirm repository visibility with the full team.
- Confirm ownership of team-created code, annotations, model weights, and images.
- Select a project licence compatible with all model and library dependencies.
- Audit third-party dataset licences and required attribution.
- Remove private metadata and images containing identifiable people.

## Information requested from the team

1. Team members' preferred responsibilities.
2. The second desktop GPU model, when known.
3. Whether image capture is acceptable for the first demo or live video is expected.
