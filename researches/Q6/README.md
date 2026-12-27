# Q6 — Coherent AI style drift and reference-cluster selection

**Question.** Can an agent identify distinct but individually coherent design/style variants of the same character across generated views and select a consistent target cluster, rather than average incompatible character proportions into an apparently plausible but wrong 3D model?

**Observation.** User feedback distinguishes Q-style versus ordinary style as changes in coherent body/head ratio, facial curves and eyes, not just localized accessory/chirality. The two new [Gemini Willow reference alternatives](../../scratch/willow/inputs/README.md) are preserved separately; proportions, eye style, hair and cape differ. These uncalibrated generated design alternatives may represent different coherent styles. Identify style from observed features and evaluate cluster compatibility before pooling.

**Hypothesis.** Confidence-aware clustering of stable whole-shape/semantic features across registered views, separate from camera and lighting nuisance, may identify internally coherent groups. Compare selection of a consistent requested target cluster against naïve pooling and a shared shape plus explicit allowed style controls; retain ambiguity when identity/style is underspecified. Request a reference consistent with the chosen target, not invent a whole group or silently average incompatible silhouettes.

**Potential controlled measurements.** Known original shape/style perturbations and generated-reference evaluations: cluster purity and target selection accuracy where true labels exist; false splits/merges, whole head/body ratio and face/eye feature errors, actual held 3D/geometry/visual quality, retained clean reference coverage, abstention, adaptation time and compute. Match observation and parameter budgets; distinguish local semantic changes (Q5), view geometry error (Q1) and coherent style drift. Whole-model style classification does not certify 3D geometry or artistic acceptance.

**Status:** planned Q only. No formal e, experiment results, universal style classifier or frozen threshold yet.
