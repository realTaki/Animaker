# Q1 — Camera, pose and reference viewing-geometry coherence

**Question.** Can we infer a consistent camera/pose from uncertain AI-generated multi-view images/video, identify which viewing directions or correspondences are inconsistent, and use actual coarse-model reprojection to guide reference correction rather than baking camera error into fitted shape?

**Hypotheses.** Stable independently visible features and nonparallel angles can improve pose estimation. Feature drift and flexible silhouette support can compensate and falsely support incorrect camera. Sector sensitivity, explicit unknowns and independent reprojection may detect conflict or support abstention; test prospectively rather than assume calibration is true from a nominal angle. Coarse geometry→image comparison is a bidirectional diagnostic, not a license to independently warp each reference.

**Metrics.** True camera/pose angular error when known, independent held reprojection/mask regional error, false acceptance/rejection, decision coverage, missing directions, localization and computational cost. Report uncertainty from viewing geometry separately from local semantic details ([Q5](../Q5/README.md)) and coherent style variation ([Q6](../Q6/README.md)). Compare matched evidence and computational budgets.

- [e1](e1/README.md): source-only calibration comparison and known-camera false-acceptance control — complete; keep negative conclusion.
- [e2](e2/README.md): sector-sensitive abstention on fresh original fixtures — independently verified limited controlled pass with measured risk/coverage trade-off.

The original prereg label Q1/e3 for coarse-model accessory conflict remains stored in its frozen source; it is now canonically [Q5/e1](../Q5/e1/README.md). It is one experiment, not duplicated or rerun because of relabeling.


## Reproducible original Q1 source

[Source package scope](SOURCE-PACKAGE.md) · [original SHA manifest](SOURCES-SHA256.json) · [common solver](common/solver.py). Both independently authored synthetic experiments share the same exact solver source, with relative links in e1 and e2. Canonical question/experiment ledgers and previously archived result notes are not duplicated or replaced: manifest entries e1/README.md and e2/README.md correspond to the verbatim e1/REPRODUCTION.md and e2/REPRODUCTION.md; e1/known-camera-veto-counterexample.md corresponds to the [existing exact evidence note](../../skills/design-to-3d/references/known-camera-veto-counterexample.md); e2/camera-abstention-replication.md corresponds to [e2/result.md](e2/result.md). All 21 supplied entry hashes independently verified with this mapping. These path-only document relocations do not change the archived original source/protocol bytes. The code and synthetic generator were independently authored for the Animaker project (repository MIT license); no third-party data or implementation copied. Run only in a fresh writable external copy with relative solver links preserved; do not overwrite frozen receipts.
