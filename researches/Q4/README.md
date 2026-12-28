# Q4 — End-to-end character reconstruction on independent concepts

**Status:** active; first actual oral-motion geometry substage completed; separate facial-component comparisons active, integrated benchmark planned.

**Question.** Can the integrated head + layered-hair pipeline reconstruct convincing, physically clean, editable 3D models from AI-generated multiview sheets / turnaround videos on unseen concepts (`Pilot`, `Manju`, `Willow`) within practical CPU-first cost?

**Evaluation.** Combine whole-form visual review, signed contour/interior-feature overlays on held views, clay vs. stylized appearance comparisons, strict crossing and GLB reload checks, and end-to-end runtime/editability across the quality–complexity frontier.

See [inverse-modeling-research.md](../../skills/design-to-3d/references/inverse-modeling-research.md) and [tasks/](../../tasks/README.md).

- [e1](e1/experiment.ipynb): actual Pilot oral motion detects intermediate crossings missed at rest; shared-cavity morph gives zero sampled crossings, matched old delta reintroduces them. Whole-character stock motion review remains open.

- [e2](e2/README.md): lash-tuft attachment and eyelid/closed/smile motion (active).
- [e3](e3/README.md): reusable teeth/tongue base, lower jaw-pivot control and bounded relief (active).
- [e4](e4/README.md): personalized neutral-to-nine expression deltas versus generic presets (actual reference acquired; test pending).
- [e5](e5/README.md): semantic retopology with UV/rig/morph transfer (planned).
- [e6](e6/README.md): standardized moving showcase versus still review as a defect detector (planned).

## Shared actual Pilot facial-reference inputs

Three original single-call ImageGen sheets use the same registered neutral Pilot video crops: [eye-only](e2/inputs/eye-reference.png), [mouth-only](e3/inputs/mouth-reference.png) and [nine expressions](e4/inputs/expression-reference.png). The [exact shared prompts and output provenance](inputs/pilot-expression-provenance.json) retain all digests, labels and the generation conditions. The neutral anchors are video frame 240 (front) and frame 284 (estimated −39.61°), registered using the established [carrier cameras](../../tasks/pilot/studies/carrier-structure/protocol/cameras.json) and [spatial-cage replay](../../tasks/pilot/studies/spatial-cage/replay.py). These are actual new generated design targets; measure registration and non-target drift before interpreting their feature changes.
