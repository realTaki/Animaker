# Q9 — Practical modeling tools and reusable starting assets

**Question.** Which available modeling operators, editable templates, asset packs, and optional authoring backends measurably improve an agent's work on the same real character-design task?

**Hypothesis.** A suitable existing operator or editable starting asset may reduce integration and local revision effort while preserving visible geometry, semantic interfaces and portability; an enhanced DCC may help when the task requires native editing or simulation. Compare matched inputs, quality gates and target edits. Keep the minimum lightweight Three.js route distinct from an optional Blender or other backend, and distinguish tool effect from starting-template effect.

**Metrics.** Actual matched-view visual quality, physical topology and attachment, local edit response and collateral changes, control count, render/export compatibility, runtime, integration effort, and human edits. Record the tool's capabilities and cost separately from the agent-skill comparison in [Q7](../Q7/README.md).

- [e1 — Actual Willow hair operator comparison](e1/experiment.ipynb): completed; both alternatives miss the preregistered criteria (NURBS 8/9, Loft 7/9). NURBS improves sampled smoothness but requires intersection and edit checks; Loft preserves section positions but changes contact and native UV correspondence. This measures localized operator behavior on an early groom, whose crown and appended curls still need whole-form redesign. First validate the complete layered hairstyle, then make artistic-quality operator comparisons.
- [e2 — Corrective bend shapes on a real elbow and knee](e2/README.md): completed, holds. At 90° the joint keeps 98 and 99% of its depth against 72 and 71% for plain skinning; two more edge loops change nothing. The hollow behind the knee is not filled.
- [e3 — Cloth panels between two border lines](e3/README.md): completed, holds once the arms are listed as things to avoid (added after the first run; without them the coat cuts into the arm). Outline within 0.1% of the hand-made coat and closer on the cape, with fewer hand-set values; one view of each panel fits worse, and there is no cloth motion. A further role study is active (assigned on main).
- [e4 — Native CPU camera verification with Three-Live](e4/experiment.ipynb): actual eight-view fixed silhouettes pass (IoU at least .99765; P95 boundary 1 px); one persistent local MCP process takes 0.646 s for the eight exact masks versus 12.424 s using cold calls. Original color/clay parity and native rig validation miss their gates. Use the optional headless route for repeated static projection evidence, alongside ordinary material/motion and strict physical geometry checks.

- [e5](e5/README.md): rig/weight stress and animation export/reimport (active).
- [e6](e6/README.md): actual body-to-garment morph follow (planned).
- [e7](e7/README.md): shared atlas, high-to-low normal and color transfer (planned).
- [e8](e8/README.md): actual official persistent Blender MCP versus repeated/batched CLI edits (planned/queued).

## Candidate Three.js agent tools

- [Google Three-Live](https://github.com/google/three-live/tree/9c1ab42abb134be10b156c7d41d0e7432531b63a) ([Apache-2.0](https://github.com/google/three-live/blob/9c1ab42abb134be10b156c7d41d0e7432531b63a/LICENSE)) documents an agent-oriented sandbox, portable CPU CLI/stdio MCP, multi-angle renders, spatial checks, reference comparisons and GLB/USDZ export. This is a promising replacement for some custom browser-capture plumbing. Its documented runtime uses Three.js r171; Animake currently pins r179. Evaluate actual character attributes, material/skin/morph support, export fidelity and diagnostic cost on the same approved source before choosing the integration. Its domain kits and optional image-to-scene route are distinct from semantic anime likeness modeling.
- [threejs-devtools-mcp](https://github.com/DmitriyGolub/threejs-devtools-mcp/tree/8151443ce29226096edac93d251ceff481111de0) ([MIT](https://github.com/DmitriyGolub/threejs-devtools-mcp/blob/8151443ce29226096edac93d251ceff481111de0/LICENSE)) provides a live development-scene bridge for geometry, material, animation, renderer and performance inspection and editing, with code-generation support. Its workflow uses a running browser/tab and injected bridge; choose this for interactive inspection of an existing Three.js application, while Three-Live's documented CPU standalone route is suited to batch verification and export.

These are source-reviewed capabilities rather than measured Animake results. [Q9/e4](e4/experiment.ipynb) now evaluates the released Three-Live CPU path on actual Animake assets; the live-browser tool remains a source-reviewed candidate.
