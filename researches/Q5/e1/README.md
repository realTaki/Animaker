# Q5/e1 — Coarse-model reprojection for local semantic consistency

**Status:** active; actual coherent-source repeat completed, coherent-negative gate 4/4 passed and independently replayed; positive conflict sensitivity remains unmeasured.

Read the single executed [experiment notebook](experiment.ipynb) for the real-model result, actual multi-angle projection figure, and the genuine Willow AI-reference side/occlusion challenge. The earlier synthetic check (historical label Q1/e3) remains in Git history.

- protocol.md, config.json: frozen question, split, thresholds.
- source_capture.py: prepare actual visible semantic observations and source-derived non-cue context; separately capture new held actual source only after fit freeze.
- fit.py, evaluate.py: original actual analytic ray/ellipsoid fit, visibility-aware triage and fixed held evaluation.
- result.json, history.json: actual aggregate, per-view outcomes, source hashes and provenance. Private target geometry and candidate parameters remain external.
- willow-observations.json, willow_board.py: genuine AI-design observations and presentation from [canonical inputs](../../../scratch/willow/inputs/README.md).

## Actual replay

Use Python 3 with NumPy, SciPy, Pillow and DejaVu Sans fonts. Use fresh private output directories. The actual source ID is [Fischl 10000031](https://hjtstudio.com/gi/10000031); exact source-array and component-manifest hashes in history.json. SOURCE is the authorized private extraction directory containing private-geometry-arrays.json, private-component-receipt.json, and original camera-observation-receipt.json. Object-list records use name, P, I, authored per-corner N, and Body material IDs mat. Component receipt records original Body hair triangle groups. No raw source included.

    python source_capture.py prepare --source "$SOURCE" --out "$PREPARED"
    python fit.py --prepared "$PREPARED" --out "$CANDIDATE"
    python source_capture.py held --source "$SOURCE" --out "$HELD" --freeze "$CANDIDATE/freeze.json"
    python evaluate.py --prepared "$PREPARED" --candidate "$CANDIDATE" --held "$HELD" --out "$EVALUATION"
    python willow_board.py --inputs ../../../scratch/willow/inputs/views/body --out "$PRIVATE_WILLOW_BOARD"

Original frozen code/config/protocol are unchanged; portable preregistration manifest replaces only absolute input prefixes with aliases. Original historical hash is in history.json. Candidate/receipt hashes include elapsed time: fresh replay may differ in hash while preserving all observations, parameters, metrics and pixels. Verify the full fresh fit-camera pair roster against config, not yaw alone. Willow presentation uses original source image bytes and Nimbus Sans font (URW Base35).

The negative cohort uses oracle visible semantic masks and nearly full source-derived non-cue context (6913 coarse triangles); it establishes actual visibility/localization under a strong prior. It cannot establish image-only reconstruction or positive detection sensitivity. Willow retains a real apparent profile-side anomaly as uncertain. This is distinct from e3 (single/two-anchor generation comparison) and e4 (temporal change).

The [independent owner replay receipt](independent-replay.json) records exact scientific fields and source/candidate-comparison images. The Willow board is byte-identical with Pillow 12.1.1 on the replay host; Pillow 13 changes only presentation pixels.
