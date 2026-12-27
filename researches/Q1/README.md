# Q1 — Camera, pose and reference viewing-geometry coherence

**Question.** Can we infer a consistent camera/pose from uncertain AI-generated multi-view images/video, identify which directions or correspondences are inconsistent, and use actual coarse-model reprojection to guide reference correction rather than baking camera error into fitted shape?

**Hypotheses.** Stable independently visible features and nonparallel angles may improve pose estimation. Feature drift and flexible silhouette support can compensate and falsely support incorrect camera. Sector sensitivity, explicit unknowns and independent reprojection may detect conflict or support abstention; test against actual calibrated game-model views and AI-generated alternatives rather than assume nominal angles are true. Coarse geometry→image comparison is a bidirectional diagnostic, not permission to independently warp each reference.

**Metrics.** True camera/pose error where known, independent held reprojection/masks, false acceptance/rejection, decision coverage, missing directions, localization and computational cost. Separate viewing geometry from local semantic details ([Q5](../Q5/README.md)) and coherent style variation ([Q6](../Q6/README.md)). Match evidence and budgets.

- [e1](e1/README.md): actual-source calibration comparison; preserve the rejected source calibration.
- [e2](e2/README.md): sector-sensitive abstention hypothesis; historical mechanism evidence retained privately, actual-data replication outstanding.
- [e4](e4/README.md): object-agnostic 64-state cyclic-orbit MAP auditing and exact slice-raycast LOVO calibration on actual game models (Lumine `10000007`, Ningguang `10000027`) and real AI 8-view sheets (including sealed downstream 3D visual-hull recovery and blind concept audits).

The original frozen experiment label Q1/e3 maps canonically to [Q5/e1](../Q5/e1/README.md), not a duplicate experiment.
