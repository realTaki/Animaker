# Research questions and controlled experiments

Animaker explores an AI-generated, algorithm-assisted modeling pipeline: one design image → imperfect multi-view reference images/video → coherent, editable, high-quality stylized anime head and hair. Fidelity, geometry, artistic quality, controllability, practical time and reasonable adaptive density matter; there is no predetermined low-poly acceptance or proven AAAA-quality result.

A **Q** is a substantive falsifiable research question. An **e** is a formal controlled experiment or closely related ablation with a defined observation split, alternatives and acceptance criteria. Diagnostics, repairs, renderer checks, source acquisitions and local visual adjustments are substeps, not new experiment IDs. Once assigned, an ID remains stable even if its result is negative.

| Question | Focus | Current status |
|---|---|---|
| [Q1](Q1/README.md) | Reference coherence, camera observability, coherent style groups and bidirectional coarse-3D reprojection for detecting inconsistent AI inputs | e1 complete, including false acceptance; e2 prospective replication in progress; e3 accessory-coherence study preregistered/in progress |
| [Q2](Q2/README.md) | Recoverable semantically editable 3D head geometry | e1 mixed/rejected whole-shape baselines; e2 scoped thin-component positives; e3 iris rejection; e4 original synthetic identifiability test under review |
| [Q3](Q3/README.md) | Hair geometry, topology and joint layer constraints | e1 scoped row-fit success, branch rejected; e2 radial-domain rejection; e3 controlled clearance under independent review |
| [Q4](Q4/README.md) | End-to-end quality, editability and efficiency on separate concepts | Planned; no final controlled benchmark yet |

**Status vocabulary:** Planned = no frozen controlled protocol. Preregistered/in progress = locked methods and split, not a result. Completed = controlled result exists; distinguish whether stated gates passed, failed, or passed only for a limited component. Rejected = candidate failed its own gate and is not promoted. Pending independent review is not an accepted result. Technical improvements do not establish whole-head/hair artistic acceptance.

Each entry links the existing canonical method or aggregate receipt, records a version or fingerprint when available, and separates logical from freshly sealed holdouts, known-mesh truth from estimated source observations, and observation from inference/oracle data. Previously opened held views remain retrospective; retuning on them is not new validation.

The [canonical research protocol](../skills/design-to-3d/references/inverse-modeling-research.md) defines the data and metric boundaries. [Known-geometry references](../references/hjt/README.md) are private methodological exercises. The independent [Pilot, Manju and Willow concepts](../scratch/README.md) are eventual examination examples, not global tuning or training sets. No HJT source asset, original source render, fitted character-coordinate array or private diagnostic is included here. Reusable methods and role-free synthetic experiments may be archived separately after independent review.
