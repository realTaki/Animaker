# Q9 — Practical modeling tools and reusable starting assets

**Question.** Which available modeling operators, editable templates, asset packs, and optional authoring backends measurably improve an agent's work on the same real character-design task?

**Hypothesis.** A suitable existing operator or editable starting asset may reduce integration and local revision effort while preserving visible geometry, semantic interfaces and portability; an enhanced DCC may help when the task requires native editing or simulation. Compare matched inputs, quality gates and target edits. Keep the minimum lightweight Three.js route distinct from an optional Blender or other backend, and distinguish tool effect from starting-template effect.

**Metrics.** Actual matched-view visual quality, physical topology and attachment, local edit response and collateral changes, control count, render/export compatibility, runtime, integration effort, and human edits. Record the tool's capabilities and cost separately from the agent-skill comparison in [Q7](../Q7/README.md).

- [e1 — Actual Willow hair operator comparison](e1/experiment.ipynb): completed; both alternatives miss the preregistered criteria (NURBS 8/9, Loft 7/9). NURBS improves sampled smoothness but requires intersection and edit checks; Loft preserves section positions but changes contact and native UV correspondence. This measures localized operator behavior on an early groom, whose crown and appended curls still need whole-form redesign. First validate the complete layered hairstyle, then make artistic-quality operator comparisons.
- [e2](e2/experiment.ipynb): actual native Pilot elbow/sleeve corrective (5/7 negative). Held local volume error −83.6%, area error −64.4%, new strict pairs 42–835. The separate simplified bend/thickness study in [PR #8](https://github.com/realTaki/animake/pull/8) remains pending review.
- [e3](e3/experiment.ipynb): actual two-border broad cloth panels (negative in both Pilot and Willow; held contour misses, large strict self crossings; source/geometry replay exact).
- [e4 — Native CPU camera verification with Three-Live](e4/experiment.ipynb): actual eight-view fixed silhouettes pass (IoU at least .99765; P95 boundary 1 px); one persistent local MCP process takes 0.646 s for the eight exact masks versus 12.424 s using cold calls. Original color/clay parity and native rig validation miss their gates. Use the optional headless route for repeated static projection evidence, alongside ordinary material/motion and strict physical geometry checks.

- [e5](e5/experiment.ipynb): actual rig roundtrip rejected both Blender 4.3.2 (compatibility export) and 5.2.6 LTS (pristine export). Actual Head scale 1.12→1.00, 30/34 zero rest mappings, mapped Walk max 19.386 mm; resource/presence checks alone insufficient.
- [e6](e6/README.md): actual body-to-garment morph follow (planned).
- [e7](e7/README.md): shared atlas, high-to-low normal and color transfer (planned).
- [e8](e8/experiment.ipynb): six actual native edits across 12 reopened scenes exactly match; original SIGINT lifecycle misses the latency gate (17.62 s), separately locked terminate/wait repeat 2.745 s vs repeated CLI 10.379 s, batch 2.014 s. Warm edit 12.52 ms.
- [e9 — Connected body, palm and foot starting cages](e9/README.md): planned, source-method group G1.
- [e10 — Layered hair and garment dynamics](e10/README.md): planned, source-method group G4.

## Candidate Three.js agent tools

- [Google Three-Live](https://github.com/google/three-live/tree/9c1ab42abb134be10b156c7d41d0e7432531b63a) ([Apache-2.0](https://github.com/google/three-live/blob/9c1ab42abb134be10b156c7d41d0e7432531b63a/LICENSE)) documents an agent-oriented sandbox, portable CPU CLI/stdio MCP, multi-angle renders, spatial checks, reference comparisons and GLB/USDZ export. This is a promising replacement for some custom browser-capture plumbing. Its documented runtime uses Three.js r171; Animake currently pins r179. Evaluate actual character attributes, material/skin/morph support, export fidelity and diagnostic cost on the same approved source before choosing the integration. Its domain kits and optional image-to-scene route are distinct from semantic anime likeness modeling.
- [threejs-devtools-mcp](https://github.com/DmitriyGolub/threejs-devtools-mcp/tree/8151443ce29226096edac93d251ceff481111de0) ([MIT](https://github.com/DmitriyGolub/threejs-devtools-mcp/blob/8151443ce29226096edac93d251ceff481111de0/LICENSE)) provides a live development-scene bridge for geometry, material, animation, renderer and performance inspection and editing, with code-generation support. Its workflow uses a running browser/tab and injected bridge; choose this for interactive inspection of an existing Three.js application, while Three-Live's documented CPU standalone route is suited to batch verification and export.

These are source-reviewed capabilities rather than measured Animake results. [Q9/e4](e4/experiment.ipynb) now evaluates the released Three-Live CPU path on actual Animake assets; the live-browser tool remains a source-reviewed candidate.
