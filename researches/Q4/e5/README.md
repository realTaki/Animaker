# Q4/e5 — Geometry-preserving semantic retopology and transfer

**Status:** evidence ready. Actual A/B and hybrid C source and native readback; owner archive pending.

**Question.** Can curvature-adaptive, motion-guided edge flow reduce geometry cost while retaining the source shape, projected appearance and existing editable mouth/eye motion more faithfully than generic simplification at the same triangle budget?

**Arms.** Original dense verified actual mesh; standard geometry simplification at a locked target budget; semantic retopology with motion-driven eye/mouth loops and regular forehead/cranium, matching that budget where feasible. Transfer UVs, materials, skin weights and native expression targets by source-correspondence rules. Keep material/camera/render/settings identical and compare actual ordinary GLB reload at rest and motion; record topology changes and resource/runtime separately.

**Metrics.** Triangle count and time, symmetric sampled surface and normal error, held silhouettes, texture and UV error, lid/lip rim drift and intermediate crossed/degenerate faces, rig/animation preservation, one-control edit effort and measured render time. Evaluate actual appearance/shape separately from technical transfer. A suitable dense baseline and threshold protocol will be frozen in advance.

**Basis.** [KYS's retopology method and reported model-specific reduction](../../../references/yskim-live2d-methods.md). See the existing [Q9](../../Q9/README.md) practical tool comparisons and [Q2/e6](../../Q2/e6/experiment.ipynb) shared topology contracts. Actual measured source and candidate evidence awaits the current notebook archive.
