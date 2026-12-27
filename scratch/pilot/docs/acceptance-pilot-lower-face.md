# Pilot: fixed-camera lower-face acceptance

One head, unchanged skin field/camera/upper cage. Only the lower, anterior/lateral cheek and jaw handles were retained from a larger rejected candidate. Pose was registered once to the original 360° video; no local image rescaling, per-view origins, or preview-dependent geometry. The original input stays private.

- Baseline vs candidate, shared scale 200 px per head. On 32 construction poses: cheek/jaw MAE 2.739 → 1.485 px; superior vault 1.361 → 1.362.
- On ten previously reserved angular poses: cheek/jaw 1.665 → 0.973 px; vault 0.817 → 0.816. Neck was not a target, 2.584 → 2.624 on this subset.
- Additional privately pre-registered audit after freezing executable SHA-256 52d53c6699a2d4672ac9780d8bdc45d4f7833a3f17eb222e8c09d0f8c2990f39: eight unused guard-band angles and eight new interpolation frames from the same video. Target cheek/jaw surfaces were visible in two guard-band and four interpolation samples, respectively 1.578 → 1.000 and 2.758 → 1.406. Vault was unchanged to 0.002 px; two posterior neck angles regressed locally. This is evidence for the lower-cheek/jaw edit, not whole-head, neck, ocular, pinna or cross-character approval. Newly opened angles are not blind for future candidates.
