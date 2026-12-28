# Modeling benchmark tasks

Each task gives an agent an actual character design, registered reference inputs and an editable target. Compare the same input roster and required output across the agent's own modeling, shared templates and source asset packs, skills, and specialized tools. Pilot, Manju and Willow are independent character designs; their current work is an experimental baseline rather than accepted ground truth.

| Task | Focus |
|---|---|
| [Pilot](pilot/README.md) | Stylized head, optical parts and layered hair, with portable rig and motion |
| [Manju](manju/README.md) | Neutral head, face details, expressive layered hair and deformations |
| [Willow](willow/README.md) | Distinctive face and flowing hairstyle, then articulated body and wardrobe |

**Common evaluation.** Record the exact input manifest, tool/skill/template and model versions, allowed resources and elapsed modeling/human-edit time. Deliver editable authoring geometry and a standard GLB with named parts, visible material channels and any requested expression/rig interfaces. Inspect matched reference/neutral clay/toon renders across front, obliques, sides and rear; test held views separately and count uncovered uncertainty. Measure actual topology, intersections, component and interface integrity, edit locality, portable reload and supported poses. Combine numerical diagnostics with an explicit aesthetic assessment. Record failed gates and time as observed; current task baselines do not confer production acceptance.

Each folder contains `inputs/`, reference provenance, existing role-specific authoring sources, and build/export/test commands. Put reusable operators and QA in [base/](../base/README.md), and substantive comparisons in [researches/](../researches/README.md). Keep any optional source asset pack versioned/attributed so task results remain comparable.
