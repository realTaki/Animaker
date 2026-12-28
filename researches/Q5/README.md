# Q5 — Local semantic detail consistency in AI reference images

**Status:** active; real-data studies included.

**Question.** When AI-generated views disagree on a local part (e.g., mirrored accessories, missing/duplicated elements, handedness swaps, or inconsistent overlap), can coarse-3D reprojection and semantic-part identity distinguish genuine conflict from ordinary occlusion, localize the inconsistent region, and select a clean fix or abstain?

**Metrics.** Conflict precision/recall and localization, handedness/part-count accuracy, false-positive rate on coherent views, downstream 3D quality, and runtime.

- [e1](e1/experiment.ipynb): actual coarse-model chirality/occlusion (coherent-negative stage 4/4; 6 to 0 false flags on 30 known coherent observations; no positive sensitivity measured).
- [e2](e2/README.md): opposite-view mirror check on eleven real AI sheets, plus a worked sword-side conflict (positive for repeated panels; misses a front-oblique posing as a rear-oblique).
- [e3](e3/experiment.ipynb): actual Fischl one-vs-two anchor comparison. 3/4 gates; zero contradictions in either arm prevents a positive primary result.
- [e4](e4/experiment.ipynb): actual Willow video temporal residual. Motion compensation misses the distinction between a known abrupt change and ordinary changing visibility; primary gate fails.

- [e5](e5/experiment.ipynb): actual staged flat-color/structure/eye part extraction vs one-shot on identical Willow/Manju anchors, eight exact obtained images; 5→6 visible contradictions, strict 2/4 reject. One independent opaque reader plus later nonblind author; staged fixes one Manju eye-side cue but worsens visible landmarks and other defects; title glyph contamination limits nominal extraction proxies.
