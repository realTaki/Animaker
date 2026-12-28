# Q4/e4 — Personalized expression controls from role-specific images

**Status:** active; neutral-anchored nine-expression reference acquired, actual matched control test pending.

**Question.** Does measuring expression-specific motion from a character's own neutral image and nine labeled expression proposals improve likeness and motion over fixed generic presets?

**Arms.** Use the same actual native head/rig and neutral source for both arms: existing generic presets versus role-specific deltas from nine separately labeled, registered expression targets (e.g., neutral is the anchor and visible eyebrow shape, lid closure, pupil/iris appearance and mouth are independently measurable). Hold input budget and expression vocabulary fixed, label generated reference uncertainty and reject or correct inconsistent non-target changes rather than treating image pixels as 3D truth. Both arms drive physical morph/rig controls and optical/appearance parameters, preserving all unaffected regions. Shared eye/mouth construction evidence comes from [Q4/e2](../e2/README.md) and [Q4/e3](../e3/README.md); avoid duplicating either component comparison.

**Metrics.** Source-registered per-feature landmark delta and contour error, identity drift in unchanged regions, intermediate expression continuity/contact/clearance, held oblique renders, blind motion readability and control reuse. Save generated expressions in an explicit role/experiment register with original bytes, prompt, provenance and fixed labels. Use independent visual review for the fidelity/appeal decision. No measured result yet.

**Basis.** [KYS's neutral-to-nine and expression motion posts](../../../references/yskim-live2d-methods.md). The generic-versus-personalized test separates actual observation quality from shape-control capacity.

**Actual target input.** [Original generated expression sheet](inputs/expression-reference.png) and [exact shared prompt and provenance](../inputs/pilot-expression-provenance.json) (one call, original PNG; target design art, not 3D truth). Its original neutral anchors are the registered Pilot frame crops described in the [spatial-cage study](../../../tasks/pilot/studies/spatial-cage/results/receipt.json). Verify non-target alignment and feature drift before extracting target deltas.
