# Q1/e1 — Landmark reprojection vs. silhouette consistency in source calibration

**Status:** completed (negative for naive landmark-only camera update).

**Design.** On the Pilot turnaround, compare nominal registration against bounded smooth yaw and optional constant axis tilt, evaluating both held-out landmark classes and independent visual-hull silhouette support.

**Result.** Smooth yaw correction improved held landmark prediction, but degraded held silhouette support across every measured macro-region (aggregate error `3.358 -> 4.370 px`), and adding shared axis tilt gave no further improvement. We kept the prior camera registration.

**References.** [Source-camera calibration](../../../skills/design-to-3d/references/rigid-source-calibration.md) · [Pilot input manifest](../../../scratch/pilot/inputs/manifest.json).
