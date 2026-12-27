# Q3/e3 — Continuous coupled layered clearance

**Status:** diagnostic completed; local uncoupled smoothing rejected (coupled multi-lock solver open).

**Finding.** On Manju R85 (`73` hair meshes, `60,544 T`), pointwise postprocess clearance clipping turned one outer rear lock's bend from `3.65°` raw to `38.76°` at the hard cap (`36.17°` final). Naive isolated smoothing introduced layer and garment crossings, showing that clearance and curvature smoothing need to be solved jointly across neighboring locks while keeping roots fixed.

**References.** [Coupled clearance design](../../../base/neutral-study/continuous-cross-layer-clearance.md) · [Manju migration receipt](../../../scratch/manju/migration-receipt.json).
