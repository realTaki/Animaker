# Q5 — Local semantic detail consistency in AI reference images

**Question.** When independently generated views disagree about a local part, can an agent use semantic-part identity and actual coarse-3D reprojection to distinguish real spatial/semantic conflict from ordinary view-dependent appearance and occlusion, localize the affected region, and select a correction or safely abstain?

**Hypotheses.** Handedness and local accessory-side swaps, mirrored images, inconsistent part topology/count, missing or duplicated elements and inconsistent overlap are distinct from camera/pose error (Q1) and coherent global style change (Q6). Given stable anchors, the same physical part should project consistently. Compare observed visibility to a shared model rather than force every missing pixel or apparent outline into a fixed anatomical seam. Reflection/side hypotheses must preserve valid camera/identity conventions, not arbitrarily mirror original input images. When all candidate explanations are compatible with observed pixels, ask for a more informative observation.

**Metrics.** Controlled conflict specificity, precision/recall and localization, side/chirality error, part topology/count agreement, false-positive corrections on valid coherent inputs, unknown/occluded case abstention, retained clean held geometry/semantic reprojection, and computational cost versus clean controls. A correct conflict diagnosis is not automatically a correct geometry edit.

- [e1](e1/README.md): original controlled accessory-side/chirality localization under occlusion and benign variations — historical private mechanism check; actual game/AI-reference evaluation outstanding. Originally frozen under Q1/e3; canonical label Q5/e1. No separate duplicate experiment.
