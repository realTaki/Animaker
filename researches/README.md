# Research questions and controlled experiments

Animaker explores an AI-generated, algorithm-assisted modeling pipeline: one design image → imperfect multi-view reference images/video → coherent, editable, high-quality stylized anime head and hair. Fidelity, geometry, artistic quality, controllability, practical time and reasonable adaptive density matter; there is no predetermined low-poly acceptance or proven AAAA-quality result.

**Current evidence strategy.** Prioritize actual existing game-model renders (when rights permit) and actual AI-generated multi-view reference images/video, including pairs with known source geometry. These are the main performance and robustness evidence; unknown-source character designs remain separate evaluation cases. Artificially authored synthetic geometry is useful only for narrow controlled mathematical, mechanism, identifiability and engineering regression checks. Keep synthetic-only research outputs, aggregate performance tables, generated fixtures and results in the private reproducibility record rather than publishing them here. Do not reclassify historical data or cite synthetic performance as evidence of real character quality. Keep reusable, role-neutral code and its ordinary regression tests.

A **Q** is a substantive falsifiable research question. An **e** is a formal controlled experiment or closely related ablation with a defined observation split, alternatives and acceptance criteria. Diagnostics, repairs, renderer checks, acquisitions and visual adjustments are substeps, not new experiment IDs. Once assigned, an ID remains stable even if its result is negative or its controlled evidence is retained privately.

| Question | Focus | Current repository evidence |
|---|---|---|
| [Q1](Q1/README.md) | Camera/pose/reference viewing geometry and bidirectional coarse-3D reprojection | e1 actual-source calibration comparison; e2 private mechanism check; e4 actual-model & real-AI orbit MAP + LOVO calibration (completed) |
| [Q2](Q2/README.md) | Recoverable semantically editable 3D head geometry | e1 actual known-mesh baselines; e2 measured isolated components; e3 actual iris-domain limits; e4 private identifiability check |
| [Q3](Q3/README.md) | Hair geometry, topology and joint layer constraints | e1 actual side-lock inverse study and rejected independent Keqing all-run topology and smooth-ribbon depth follow-ups; e2 actual cap/fringe domain; e3 actual role clearance-operation diagnostic |
| [Q4](Q4/README.md) | End-to-end quality, editability and efficiency on separate concepts | Planned; no final benchmark |
| [Q5](Q5/README.md) | Local semantic detail inconsistency, chirality, count/topology and visibility | Actual reference concern identified; e1 reserved historical internal mechanism check, real-data validation outstanding |
| [Q6](Q6/README.md) | Coherent style drift and selecting mutually consistent reference clusters | Actual design alternatives identified; controlled real-data evaluation planned |
| [Q7](Q7/README.md) | Skill/prompt alone versus additional dedicated algorithms/tools on the same underlying agent | Planned; no e before actual protocol freeze |
| [Q8](Q8/README.md) | Resource-efficient learned 3D generation and predictive latent editability | Planned lower-priority backlog; primary-source resource comparison only, no e or training |

**Cross-cutting agent robustness.** Identify and localize perturbations, separate viewing geometry, local semantic details and coherent style shifts, and correct only when evidence supports the correction. Compare with clean actual inputs and quantify real geometry/semantic outcomes, time/compute, false corrections, false rejects and decision coverage. Preserve uncertain/occluded cases; request another helpful view or abstain when multiple physical explanations remain. A plausible image, more faces or smaller fit residual is not robustness itself.

**Status vocabulary:** Planned = no frozen controlled protocol; preregistered/in progress = locked methods and split, not a result; completed = controlled evidence exists; rejected = candidate failed its own gate and is not promoted. Private synthetic-only checks do not imply real-data acceptance. A scoped component result is not whole-head/hair artistic approval.

The [canonical research protocol](../skills/design-to-3d/references/inverse-modeling-research.md) defines the data, provenance and metric boundaries. [Known-geometry references](../references/hjt/README.md) are private methodological exercises. [Pilot, Manju and Willow](../scratch/README.md) are eventual examination examples, not global tuning/training sets. Original game geometry, textures, original source-render pixels, fitted character arrays and private diagnostic artifacts remain outside Git.

Use **English** for GitHub-facing research summaries, protocols, experiment figures, labels/captions and reproduction outcomes. User-facing analysis can be Chinese. If frozen historical source creates another-language figure, preserve its exact source/evidence privately and produce a separate English-label presentation variant if suitable; never change numeric results or overwrite the original evidence.
