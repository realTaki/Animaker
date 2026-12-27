# Q1/e2 — Sector-sensitive camera abstention

**Repository status:** retained experiment identifier; controlled mechanism evidence is internal, not a published model-performance result. Actual-data evaluation outstanding.

**Question.** Does checking camera sensitivity to missing independent semantic/angle regions help prevent harmful corrections where reference features move or disagree?

Compare the existing shared-camera marker/silhouette veto against an uncertainty-aware abstention policy using actual source-view sets and independently known cameras where available. Measure false correction, missed beneficial correction, decision/observability coverage, true pose error where known, held regional silhouette support and practical cost. Preserve the same underlying observations and keep unknown source identities distinct. No threshold should be treated as universally valid from artificial geometry.

See the [source-camera method](../../../skills/design-to-3d/references/rigid-source-calibration.md), [e1 actual-source observation](../e1/README.md) and [current evidence strategy](../../README.md). No synthetic-model result, generated fixture, source package or numeric synthetic score is published here.
