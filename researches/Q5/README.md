# Q5 — Local semantic detail consistency in AI reference images

**Status:** in progress (`e2` measured on real sheets; automatic part-level localization open).

**Question.** When AI-generated views disagree on a local part (e.g., mirrored accessories, missing/duplicated elements, handedness swaps, or inconsistent overlap), can coarse-3D reprojection and semantic-part identity distinguish genuine conflict from ordinary occlusion, localize the inconsistent region, and select a clean fix or abstain?

**Metrics.** Conflict precision/recall and localization, handedness/part-count accuracy, false-positive rate on coherent views, downstream 3D quality, and runtime.

- [e1](e1/README.md): archived synthetic chirality/accessory localization note.
- [e2](e2/README.md): opposite-view mirror check on eleven real AI sheets, plus a worked sword-side conflict (positive for repeated panels; misses a front-oblique posing as a rear-oblique).
