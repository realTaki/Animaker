# Actual Q2/e1–e3 study drivers

These are the actual historical experiment scripts used on one authorized, private Lumine known-model reference. [Source lineage](source-lineage.json) identifies the original script hashes, path-adapted script hashes and corresponding historical private result/pre-fit receipt hashes. The study code is shared across the three entries because later optical experiments import the original camera and fit helpers. See [e1](../e1/README.md), [e2](../e2/README.md), [e3](../e3/README.md) and the existing source-free aggregate reports. English analytical figures reuse the actual archived source/candidate display pixels; they are not new fits.

## Input identity and scope

Use an authorized local truth dataset with the paths and exact receipts listed in external-input-receipts.json. The root camera receipt supplies the actual camera basis, orthographic scale, expected input hashes, source geometry filename, and fixed fit/held sets. Its source NPZ has source point, index and semantic arrays for measurement. The dense receipt has actual RGB, foreground and separate semantic label observations, with separate evaluation-only geometry/depth/ID files. The isolated eye ornament, crease and iris receipts describe exact per-instance observations and the evaluation-only depth/triangle-identity files. The multi-axis receipt has seven fit views; the ten reserved evaluation views are separate.

These private model/observation inputs and candidate meshes are external requirements, not included here. No automatic download. Replaying the original code requires the exact dataset (or a separately regenerated, verified equivalent); matching an input hash is not implied by having downloaded the character. An authorized source snapshot must be prepared outside the repository.

The early drivers load actual source and fit/held observations into one process for convenience. Their fitting objectives use the designated observations or explicitly labeled oracle information; they are logically separated, not process-level isolated blind evaluations. The dense tracking and later candidates record pre-fit or candidate receipts to distinguish training and posterior truth diagnostics. The multi-axis iris pair has distinct training and held scripts and an independently sealed holdout roster. Oracle correspondences, visible component IDs, and source depth are known-source diagnostic observations, not automatically available from ordinary generated reference images.

## Run the historical driver sequence

Install requirements in a private research environment with Python 3.12 and an authorized source dataset and repository checkout. The historical cloud environment used NumPy 2.3.5, SciPy 1.17.0, OpenCV 4.11.0, VTK 9.3.1 and Pillow 13.0.0. The shared helper hashes are validated by the entry point. The adapted drivers were syntax-checked and their exact external camera receipts, original shared solver/QA helper hashes and runtime imports were checked successfully on the original cloud machine. The entire historical experiment suite was not rerun just to archive it.

Example, from this directory:

    python run.py check --source-root /private/authorized/truth --repo-root /path/to/animaker --work-dir /private/outputs/q2
    python run.py init --source-root /private/authorized/truth --repo-root /path/to/animaker --work-dir /private/outputs/q2

Then replace init with each named stage below, maintaining the same external working directory. It contains the actual script copies and may contain private model-derived outputs; it must stay outside the repository.

| Order | Stage | Actual experiment / dependency |
|---|---|---|
| 1 | e1-visible-hull | Fixed camera grid and actual visible-source silhouette/depth evaluation. |
| 2 | e1-semantic-chart | Front-chart topology, explicit oracle correspondence/depth comparisons. |
| 3 | e1-rgb | Initial direct optical flow comparison. |
| 4 | e1-dense | Actual dense 5–10° tracking and component-aware tracks; writes dense pre-fit receipt. |
| 5 | e1-observability | Uses frozen dense observations and prior result for posterior support ablations. |
| 6 | e1-curves | Visible semantic seam comparison; consumes dense pre-fit receipt. |
| 7 | e1-interior | Uses semantic-curve pre-fit and original script helpers. |
| 8 | e2-visible-optics | Actual scene-visible separate optical patches, using dense pre-fit source observation identity. |
| 9 | e2-isolated-optics | Actual isolated ornament masks, using prior visible optical pre-fit. |
| 10 | e2-crease-scene, e2-crease-isolated | Separate actual crease masks; the scene category mask receipt is required. |
| 11 | e2-optical-readback, e2-optical-edit, e2-crease-check | Independent actual GLB/attachment and edit-response readbacks on private outputs. |
| 12 | e3-iris-outline | Actual isolated iris outline-only fit, uses prior dense/optical/crease outputs. |
| 13 | e3-iris-markers | Requires the exact originally frozen iris support pre-fit and original oracle-marker observations (both hashes asserted). |
| 14 | e3-iris-oracle-posthoc | Actual source-assisted posterior bound, not a normal RGB observation method. |
| 15 | e3-multiaxis-fit | Actual seven-view fit, initially sealed ten-camera roster. |
| 16 | e3-multiaxis-held | Supply --held-receipt /private/.../held_eval_only-receipt.json after the candidate freeze; historical freeze SHA is the default. |

The old marker diagnostic deliberately verifies the original prior checkpoint hash. If an independent re-fit produces a different byte-level checkpoint, reproduce that historical diagnostic from the exact externally retained prior artifact rather than bypass its identity gate. For a newly frozen multiaxis fit, inspect its sealed candidate receipt, then supply its exact hash with --iris-freeze-sha256 before evaluating; the historical original SHA remains the default. Some numerical environments change geometry export bytes; distinguish a new replay from a historical byte-exact result.

The two original source-category/marker preparation scripts are included as code (prepare-crease-observation-masks.py and prepare-iris-marker-observations.py). They generate private files inside the source dataset root and read actual source triangle IDs or actual depth to create oracle observations. Run them only on an authorized private working copy when recreating the historical observation dataset; the default stage sequence expects those already prepared exact receipts. They are not image-based predictors.

The only code adaptations are environment-derived input/repository paths, ordinary installed dependency imports, and the explicitly sealed fresh checkpoint option on the multiaxis held evaluator. The historical raw candidate/results are deliberately external; existing Q2/hjt summaries record their observed values. Reuse those historical aggregates for cached analysis. A new run, if performed, writes its own results to the private work directory.

Figures: [e1 semantic fit](e1-actual-semantics.jpg), [e2 actual optical layers](e2-actual-optical-layers.jpg), [e3 iris observability](e3-actual-iris-observability.jpg). The relabel_figures.py script draws the English panels from the externally retained original actual screenshot boards; it does not re-estimate a model.
