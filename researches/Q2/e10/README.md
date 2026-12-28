# Q2/e10 — Smooth base geometry plus bounded normal relief

**Status:** active; matched actual-source experiment in preparation.

**Question.** Can a contour-defined smooth surface provide the stable low-frequency shape while attenuated integrated normal residual supplies useful local facial relief?

**Arms.** Reuse [Q2/e9's](../e9/experiment.ipynb) exact known Lumine masks, cameras, semantics, source and three authorized generated normal maps. Compare a contour/silhouette-based smooth carrier, the existing normal-integration reconstruction, and the same carrier with bounded localized normal-derived relief. Keep fit/held observations, controls for layer depth anchors, and the independent evaluator fixed. Record exact support and any remaining distinctions between the candidate representations. The already examined source and poses support a controlled extension on this subject; fresh subjects can test generalization later.

**Metrics.** Actual common-visible depth MAE and coverage, near/mixed held projections, contour drift, physical facet/normal regularity, seam and layer offset error, dense-region relief and editability. Include actual clay and source comparison, numerical thresholds predeclared by the experiment owner before fitting. A useful relief field should add local shape without introducing large-scale cranial ripples or unstable orbital depth. Scope: visible surface versus complete editable head remains explicit.

**Basis.** [Q2/e9](../e9/experiment.ipynb) demonstrated substantial local depth improvement but unmerged layers. See [KYS's face, skull and oral workflow](../../../references/yskim-live2d-methods.md) for the contour-base plus residual proposal. No new result is recorded yet.
