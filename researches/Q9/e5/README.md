# Q9/e5 — Rig/weight stress and animation export roundtrip
**Status:** active; assigned actual native-asset study. Freeze exact rig, clips, trajectories, runtime and comparison tolerance before export.

**Question.** Does the optional Blender export/reimport workflow preserve native motion and editable semantic bindings of an actual existing role as reliably as the current direct GLB? The prior [actual static compatibility check](../../../references/blender-skills-tooling-review.md) reproduced resolved geometry but did not establish animation fidelity.

**Arms.** Actual existing native GLB baseline versus import/validated Blender authoring/export/reload (same actual mesh/rig, selected clip roster, exact pose samples and intended export resources). Select a runtime-compatible action reader and compare the resolved object set.

**Measures.** Actual joint transforms and semantic surface anchors throughout representative clips, skin-weight and morph delta support after seam reindexing, blink/jaw, body/head turns and intermediate contact, material/UV/texture and clip inventory, size and runtime. Use native independent readback; predeclare tolerances and report incompatibilities rather than inferring parity from static geometry. [Pinned upstream exporter/checker](https://github.com/EL4CTEO/blender-skills/tree/d26a1324ab74b5e1b952b1f7d5e776231d3aae8e/skills/blender-export-pipelines).

The prior static and action-query compatibility results used Blender 4.3.2 and remain historical version-specific evidence. The new actual roundtrip should use a supported 5.1+ portable Blender host (prefer compatible current 5.2 LTS) and report exact native APIs and exporter behavior.
