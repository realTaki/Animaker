# Q1/e1 — Independent camera/feature versus silhouette validation

**Repository evidence:** actual generated Pilot turntable observation and negative source calibration comparison.

**Design.** Compare shared-axis phase/bounded smooth yaw and optional fixed tilt against existing registration, using excluded marker classes and held angular groups alongside independently constructed silhouette support. Separate feature matching, camera and unknown shape.

**Observed result.** Held independent marker prediction improves, but all measured macro-region silhouette supports regress (aggregate 3.358 → 4.370 px); shared tilt adds no independent improvement. Keep the prior camera. This is an actual observed-source comparison, not known true camera, an independent character or blind population validation.

**Sources.** [Rigid source-camera method](../../../skills/design-to-3d/references/rigid-source-calibration.md) and [Pilot input provenance](../../../scratch/pilot/inputs/manifest.json). The method is not independently validated on a broad game-model/AI-image collection. Additional controlled mechanism evidence/source is kept privately, not used here as main performance evidence.
