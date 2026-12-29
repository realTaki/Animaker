# Q1 — Camera, pose, and reference viewing-geometry coherence

**Question.** Can we infer consistent camera poses from imperfect AI-generated multi-view images or video, detect flipped or drifted views, and use coarse-3D reprojection to guide reference correction rather than baking camera error into 3D shape?

**Hypotheses.** Stable visible features and wide-baseline angles constrain pose better than clustered frames, while flexible silhouettes can hide wrong cameras. Checking both feature reprojection and geometry-free visual-hull consistency (with an abstention gate on bad masks) detects wrong-side flips and harmful yaw shifts on real AI sheets.

**Metrics.** True camera/pose error where known, held-view reprojection/mask IoU, flip detection accuracy, abstention rate, downstream 3D error, and runtime.

- [e1](e1/experiment.ipynb): actual-source Pilot camera/contour and known-source Lumine versus generated face-shell checks (both reject automatic correction).
- [e2](e2/experiment.ipynb): real-source sector-sensitive abstention (4/6 negative: all arms accept five beneficial and zero harmful; six extra AI warnings have unknown yaw truth).
- [e4](e4/experiment.ipynb): object-agnostic 64-state cyclic-orbit MAP auditing and exact slice-raycast LOVO calibration on actual game models (Lumine `10000007`, Ningguang `10000027`) and real AI 8-view sheets; later confidence-weighted and local-axis held tests fail, while the Barbara boundary-band comparison passes all six scoped silhouette gates.
- [e5](e5/experiment.ipynb): turn angles of AI turntable films from marks followed on the face and ears, without the outline. Within about 1° on average on two heads with a known turn while marks are in view; on Pilot, Manju and Willow the angles read by eye were 7 to 8° off on average. A bare back of the head cannot be dated this way.

(Historical label `Q1/e3` maps to [Q5/e1](../Q5/e1/README.md).)

- [e6 — Actual source-only semantic feature/local projected curve qualification](e6/experiment.ipynb): Willow face camera1.123px RMS, held tip errors existing native85.42/103.66→source estimate5.28/1.09px; three additional conditional semantic tracks and local straight/quadratic held path7.813→1.016px,8/9 correlated camera variations. Independent real Pilot source cohort has internally qualified face camera1.506px but both actual full3D terminal tracks reject (train10.886/15.010px, vertical drift, horizontal-only exploratory diagnostic). All actual holds feature-only on historical source; conditional eye gauge, no metric truth or mesh edits. [Optional projected curve](../../base/fit/projected-curve-fit.md).
- [e7 — Actual stable RGB optical cue vs whole silhouette](e7/experiment.ipynb): two original CC0 Akane ear endpoints, same known native dictionary and unknown training yaw only. Both recover all six true lattice yaws and exact native shape, both7/7 model gates; B7/7 conditional comparative noninferiority, not superiority. Actual 10 held same-camera RGB views exact. Known gauge/ideal source, not arbitrary unknown-camera/new identity evidence.

- [e8 — Native perspective vs orthographic shape inverse](e8/experiment.ipynb): real Akane author eye shape dictionary, exact original ordinary RGB observations, fixed cameras except declared family/range. Joint held silhouette .88472→.98769/red .64503→.93415, true geometry already nearly exact. A0/3 B1/3 all-gate pass; one native blink adds4 pairs and one perspective distance error21.86%. Local rank not global identifiability, mixed mechanism/strict reject.

- [e9 — Joint native accessory side and camera chirality](e9/experiment.ipynb): true CC0 Akane separate native asymmetric ring and independent red hairpin marker, absolute yaw magnitude known, eight signed native source observations. A local RGB+silhouette and B adds qualified marker (5/8,3 fallback); both exact8/8 and five fresh held actual RGB/P/I/UV exact. Same nearest joint rival margin .057846, no further sampled ambiguity reduction; relative2/3 reject incremental benefit. Not arbitrary mirroring or camera robustness.
