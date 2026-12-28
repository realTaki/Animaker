# Q9/e7 — Shared-atlas UV budget and high-to-low surface transfer
**Status:** planned. No measured result yet.

**Question.** Does deliberate per-island texel allocation and verified high-to-low normal/color transfer improve actual held close-up appearance on a reduced editable character mesh?

**Arms.** Same actual high-detail source and one fixed low-detail target with named semantic regions; compare existing UV/transfer method versus per-island area and screen-priority budget, shared padding-aware pack, and actual face-corner correspondence/visibility-based transfer. Separate UV packing from transfer effects in the frozen ablation. Use a real role or authorized artist model with available source texture and known matching geometry; keep target geometry and material roster fixed.

**Measures.** Per-island density/spread, deliberate/non-deliberate overlap, source-to-target correspondence coverage, mip seam/padding, angular normal error, held color and outline/close-up error, protected material/skin/morph bindings, visual readability and runtime; evaluate actual exported mesh and resampled texture. [Pinned texel-density implementation](https://github.com/EL4CTEO/blender-skills/blob/d26a1324ab74b5e1b952b1f7d5e776231d3aae8e/skills/blender-retopology-uv/scripts/texel_density.py) motivates an optional workflow, and [Q10/e4](../../Q10/e4/README.md) separately tests projection from imperfect multiview images rather than same-asset high/low transfer.
