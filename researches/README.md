# Research questions and controlled experiments

Animaker studies the reconstruction of high-quality, editable stylized anime heads and hair from one design image expanded into multi-view references or video. Evaluate fidelity, geometry, aesthetics, controllability, time and adaptive density together.

Use authorized game-model renders and AI-generated multi-view references, including matched known-geometry pairs, as the primary evidence. Independent design concepts are the final evaluation set. Synthetic experiments address mathematical mechanisms, identifiability and engineering regressions in the private reproducibility record; share role-neutral methods and ordinary regression tests.

A **Q** is a falsifiable research question; an **e** is a controlled experiment or related ablation with a defined observation split, alternatives and acceptance criteria. Diagnostics, repairs and acquisitions belong within their experiment. IDs remain stable across positive and negative results.

| Question | Focus | Current repository evidence |
|---|---|---|
| [Q1](Q1/README.md) | Camera/pose/reference viewing geometry and bidirectional coarse-3D reprojection | e1 actual-source calibration comparison; e2 private mechanism check; e4 full-orbit conflict audit and LOVO camera estimates (controlled actual and generated sheets) |
| [Q2](Q2/README.md) | Recoverable semantically editable 3D head geometry | e1 actual known-mesh baselines; e2 measured isolated components; e3 actual iris-domain limits; e4 private identifiability check |
| [Q3](Q3/README.md) | Hair geometry, topology and joint layer constraints | e1 actual side-lock inverse study and rejected independent Keqing all-run topology, smooth-ribbon depth and known-light multicue follow-ups; e2 actual cap/fringe domain; e3 actual role clearance-operation diagnostic; e4 compositional shell and locks (two actual reference parts; generated-sheet camera handoff correction) |
| [Q4](Q4/README.md) | End-to-end quality, editability and efficiency on separate concepts | Planned; no final benchmark |
| [Q5](Q5/README.md) | Local semantic detail inconsistency, chirality, count/topology and visibility | Actual reference concern identified; e1 reserved historical internal mechanism check, real-data validation outstanding |
| [Q6](Q6/README.md) | Coherent style drift and selecting mutually consistent reference clusters | Actual design alternatives identified; controlled real-data evaluation planned |
| [Q7](Q7/README.md) | Skill/prompt alone versus additional dedicated algorithms/tools on the same underlying agent | Planned; experiment pending protocol freeze |
| [Q8](Q8/README.md) | Resource-efficient learned 3D generation and predictive latent editability | Planned; primary-source resource comparison |

## Robustness and interpretation

Evaluate viewing geometry, local semantic details and coherent style shifts separately. Compare corrections against clean observations using geometry and semantic outcomes, time and compute, false corrections/rejects and decision coverage. Keep uncertain and occluded cases identifiable.

**Status:** Planned = protocol pending; preregistered/in progress = methods and split locked; completed = controlled evidence available; rejected = candidate failed its gate. Component results and mechanism tests address their measured scope. Whole-head/hair artistic acceptance has its own gate.

The [research protocol](../skills/design-to-3d/references/inverse-modeling-research.md) defines data, provenance and metrics. The [known-geometry catalog](../references/hjt/README.md) describes methodological exercises. [Pilot, Manju and Willow](../scratch/README.md) form the eventual examination set. Git contains shareable research summaries and methods; restricted source assets, render pixels, fitted character arrays and diagnostics stay in the private research record.

Use English for repository research summaries, protocols, figures and reproduction reports. Preserve original frozen evidence; label translated presentation variants separately.

The [history provenance map](../docs/history-provenance.md) resolves originally recorded experiment revision IDs to their current reachable equivalents.
