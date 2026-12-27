# Q1 — Reference coherence, camera observability and bidirectional correction

**Question.** Can we infer camera and semantic correspondence from inconsistent AI-generated multi-view images/video, then use a coarse editable 3D proxy and reprojection to detect/localize contradictory observations, guide reference correction or request missing views instead of baking contradictions into shape?

**Hypotheses.** Stable independently visible observations and nonparallel angles can improve pose estimation. Feature drift and flexible silhouette support may compensate and falsely support an incorrect camera. Sector sensitivity, explicit unknowns, semantic/chirality checks and independent reprojection may help detect conflict or abstain; test prospectively. Geometry→image consistency is a two-way diagnostic; neither plausible rendering nor mask agreement proves true 3D.

**Style consistency is a distinct conflict class.** User feedback on Q-style versus ordinary alternatives identifies coherent changes in body ratios and facial curves, not just a local accessory/chirality error. The two newly supplied [Gemini Willow design alternatives](../../scratch/willow/inputs/README.md) are intentionally preserved as separate candidate sources (their style/ratios differ; neither is calibrated truth). Detect clusters of mutually coherent proportions and facial/hair shape, select or request a matching set, and avoid averaging incompatible styles into one fitted model. A future controlled hypothesis should compare coherent-cluster selection against naïve pooling using held geometry/style consistency and uncertainty, separately from local accessory correction. The observation alone is not a new experiment; Q1/e3 tests local benign variation under its actual frozen design, not broad style-cluster recovery.

**Metrics.** Where known, true angular/reprojection error; independent held masks/regions, true semantic conflicts, false acceptance/rejection, detection precision/recall, localization, decision coverage, occluded versus genuinely absent features. Compare fixed observation budgets and camera/shape perturbations separately.

- [e1](e1/README.md): source-only calibration comparison and known-camera false-acceptance control — complete; keep negative conclusion.
- [e2](e2/README.md): sector-sensitive abstention on fresh original fixtures — preregistered/in progress.
- [e3](e3/README.md): coarse-model reprojection to localize accessory-side/chirality and other disagreements under occlusion — actual protocol frozen, in progress.
