# Q9 — Practical modeling tools and reusable starting assets

**Question.** Which available modeling operators, editable templates, asset packs, and optional authoring backends measurably improve an agent's work on the same real character-design task?

**Hypothesis.** A suitable existing operator or editable starting asset may reduce integration and local revision effort while preserving visible geometry, semantic interfaces and portability; an enhanced DCC may help when the task requires native editing or simulation. Compare matched inputs, quality gates and target edits. Keep the minimum lightweight Three.js route distinct from an optional Blender or other backend, and distinguish tool effect from starting-template effect.

**Metrics.** Actual matched-view visual quality, physical topology and attachment, local edit response and collateral changes, control count, render/export compatibility, runtime, integration effort, and human edits. Record the tool's capabilities and cost separately from the agent-skill comparison in [Q7](../Q7/README.md).

- [e1 — Actual Willow hair operator comparison](e1/experiment.ipynb): completed; both alternatives miss the preregistered criteria (NURBS 8/9, Loft 7/9). NURBS improves sampled smoothness but requires intersection and edit checks; Loft preserves section positions but changes contact and native UV correspondence. This measures localized operator behavior on an early groom, whose crown and appended curls still need whole-form redesign. First validate the complete layered hairstyle, then make artistic-quality operator comparisons.
- [e2](e2/README.md): corrective bend shapes on a real elbow and knee (planned).
- [e3](e3/README.md): cloth panels between two border lines on a real garment (planned).
