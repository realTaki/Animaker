# Research questions and experiments

Animake studies what AI agents need to make beautiful, editable 3D characters from designs: reusable skills, templates, source asset packs, specialized tools and modeling capability. We evaluate aesthetics, geometric fidelity, topology, editability, deformation and modeling time on shared actual reference tasks.

Primary performance evidence comes from actual game-model benchmarks (known 3D ground truth) paired with real AI-generated multi-view references, plus blind evaluation on three independent character concepts (`Pilot`, `Manju`, `Willow`). Lightweight synthetic checks are used only for unit tests and math sanity checks.

A **Q** is a research question; an **e** is a controlled experiment or ablation with defined inputs, comparisons, and measured outcomes. IDs stay stable across positive and negative results. Link consequential skill recommendations to their relevant actual Q/e or reproducible role study and describe the tested conditions; use a new e when a meaningful, unresolved choice benefits from a controlled comparison. Carry measured findings into the skill; let recurring workflow failures and important untested recommendations guide the next real experiment. This keeps established evidence and useful artistic starting heuristics easy to distinguish.

| Question | Focus | Current evidence |
|---|---|---|
| [Q1](Q1/README.md) | Camera/pose auditing, viewing-geometry coherence, and coarse-3D reprojection | [e1 actual source calibration](Q1/e1/experiment.ipynb) (Pilot and Lumine automatic correction rejected); [e2 sector-sensitive abstention](Q1/e2/experiment.ipynb) (actual 4/6 negative floor; exact independent repeat); [e4 orbit audit and confidence weighting](Q1/e4/experiment.ipynb) (mixed actual evidence; runnable AI-sheet, confidence, local axis and Barbara boundary-band studies) |
| [Q2](Q2/README.md) | Recoverable semantically editable 3D head geometry | [e1 hull and semantic chart](Q2/e1/experiment.ipynb); [e2 isolated optical layers](Q2/e2/experiment.ipynb); [e3 iris observability](Q2/e3/experiment.ipynb); [e4 fixed-camera identifiability](Q2/e4/experiment.ipynb) (actual matched arms improve frontal depth; grazing ambiguity); [e5 RGB-only track qualification](Q2/e5/experiment.ipynb) (actual observation gate fails; no fit/held); [e6 face-family topology and morphs](Q2/e6/experiment.ipynb) (9/9 same-family index arrays, actual native shape/expressions, lower-poly contrast) |
| [Q3](Q3/README.md) | Hair geometry, topology, and layered constraints | [e1 strand/cluster correspondence and view-acquisition](Q3/e1/experiment.ipynb) (twelve actual-source stages, seven separately replayed; five historical fits and verified source preparation; original Lumine row/branch stages); [e2 radial cap negative](Q3/e2/experiment.ipynb); [e3 actual Manju clearance diagnosis](Q3/e3/experiment.ipynb) (exact seven-artifact replay; Barbara fixed normal transfer 3/6 rejected); [e4 compositional hair](Q3/e4/experiment.ipynb) (known-model component gains; negative corrected AI-sheet comparison); [e7 editable card representation](Q3/e7/experiment.ipynb) (relative orientation gain; absolute 0/4; exact actual CPU replay, no inference) |
| [Q4](Q4/README.md) | End-to-end quality, editability, and efficiency on independent character concepts | Planned |
| [Q5](Q5/README.md) | Local semantic detail consistency, chirality, part count, and occlusion | [e1 coarse-model chirality and occlusion](Q5/e1/experiment.ipynb) (actual 4/4 coherent-negative stage; positive sensitivity open); [e3 single/two anchor identity](Q5/e3/experiment.ipynb) (3/4, floor effect); [e4 temporal consistency](Q5/e4/experiment.ipynb) (negative actual Willow case) |
| [Q6](Q6/README.md) | Coherent style drift and selecting consistent reference clusters | [e1 real reference families](Q6/e1/experiment.ipynb) (actual 4/7 negative; natural Willow, held Manju, real fixed-mesh controls) |
| [Q7](Q7/README.md) | Skill/prompting alone vs. dedicated algorithms/tools on the same AI agent | Planned |
| [Q8](Q8/README.md) | Resource-efficient learned 3D generation and editable latent prediction | Planned / literature comparison |
| [Q9](Q9/README.md) | Practical modeling tools, reusable starting assets, and optional authoring backends | [e1 actual Willow hair operator comparison](Q9/e1/experiment.ipynb) (NURBS 8/9, Loft 7/9; local geometry/UV comparison; whole-groom artistic redesign comes before design-quality comparison) |
| [Q10](Q10/README.md) | Editable semantic appearance on fixed 3D geometry | [e1 Willow fixed skin pigment](Q10/e1/experiment.ipynb) (exploratory source-region gain; prospective 8-view export fidelity passes, original geometry exact) |

## Status legend

- **Planned**: open question or design ready for experiments.
- **In progress**: real-data experiment assigned, queued, preparing its protocol, or running; each entry states its current phase.
- **Completed**: measured results recorded (positive, mixed, or negative).

See [inverse-modeling-research.md](../skills/design-to-3d/references/inverse-modeling-research.md), [references/hjt/](../references/hjt/README.md), and [tasks/](../tasks/README.md). Write research summaries and figures in English.

Keep one current runnable experiment entry per e (notebook where useful), with original code, protocol, dependencies, actual input provenance and measured results. Update the entry in place; Git history retains earlier revisions, including synthetic mechanism checks awaiting real-data repeats. Label a fresh authorized replay separately from aggregate inspection or asset-free smoke. Install optional notebook dependencies from [requirements-notebook.txt](requirements-notebook.txt).
