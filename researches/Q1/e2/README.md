# Q1/e2 — Sector-sensitive camera abstention

**Status:** active — independent real-data repeat queued.

**Question.** Does checking camera sensitivity to missing angular sectors or feature regions prevent harmful pose corrections when AI reference features drift or disagree?

**Next experiment.** Compare the shared-camera marker/silhouette baseline with a sector-sensitive abstention policy using actual game-model renders with known camera truth and genuine AI-generated references. Use the same input observations and candidate budgets across arms. Separate fit, threshold selection, and held evaluation before measuring true camera error, harmful corrections, conditional error, and coverage. Assess uncalibrated AI views using held evidence rather than treating their nominal yaw as true.

This is a pose-correction/abstention test distinct from [e1 source calibration](../e1/experiment.ipynb) and [e4 silhouette weighting](../e4/experiment.ipynb). See the [camera calibration method](../../../skills/design-to-3d/references/rigid-source-calibration.md). The earlier synthetic mechanism check remains in Git history. The real-data protocol, inputs and results will be recorded here after execution.
