# Q5/e5 — Staged reference preparation and semantic part extraction

**Status:** planned; matched actual image acquisitions pending.

**Question.** Does separating flat-color preparation, structural/contour guides, hidden-region completion and semantic eye/face part extraction preserve the same character design more reliably than asking one generation step to solve them together?

**Arms.** On actual source images from independently chosen roles, compare one-shot multipart generation against a predeclared staged route with flat-color face, separate outline/centerline/front-to-side transition, requested hidden-region completion, then separation of sclera/iris/pupil/highlights/lid/lash and relevant brows. Preserve the same source anchors, output schema, provider/model and overall request budget when possible, report actual call count/elapsed and unknown source occlusion. Use exact raw generated outputs; fixed acceptance criteria and independent reader(s) assess consistency. An optional provider-specific comparison is meaningful only with actual equivalent authorized models and matched settings. No assumed provider cost advantage.

**Metrics.** Identity/landmark and contour drift, part-count and mask/overlap correctness, hidden-content uncertainty, line separation integrity, registration, downstream unchanged-surface/feature reprojection, time and cost if available. Use known-model actual rendered truth controls where identity/visibility is observable. Keep source true and generated estimated cues distinct. Reuse [Q5/e3](../e3/experiment.ipynb) anchors and [Q2/e9–e10](../../Q2/README.md) for downstream normal/shape tests; [Q10/e4](../../Q10/e4/README.md) covers surface painting, not this image preparation comparison.

**Basis.** [KYS's staged face and eye preparation and provider report](../../../references/yskim-live2d-methods.md). No measured result yet.
