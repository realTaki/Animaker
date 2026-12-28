# Q2/e12 — Absolute layer placement from generated relative depth and normal cues

Read the one current [experiment notebook](experiment.ipynb) for actual measured results and visible clay comparisons.

**Strict 4/8 FAIL.** Two actual one-shot ImageGen gray-depth estimates register almost perfectly against the known real HJT silhouette, yet contain shading/appearance leakage and poorly constrained absolute depth. Exact previous Q2/e9 AI normals outperform them by a wide margin on matched pixel support: observed common true-depth MAE A silhouette 15.22 / N normal 11.79 / D depth 40.20 / C combined 40.07 mm. Four novel near-held cameras: A 14.65 / N 9.08 / D 30.48 / C 29.68 mm. The generated depth maps have positive but weak observed near-depth Spearman rank (.241/.309). Even post-hoc evaluator-only true affine gauge gives 21.95/19.27 mm observed MAE, worse than the normal-only arm. Silhouette-consistent absolute gauge is broad and can prefer the wrong sign, and the held output shows double surfaces. A gray image that resembles a depth map is not automatically a metric depth observation.

## Experiment and acquisition

Same actual private HJT Lumine source and original Q2/e9 0°/±45° oracle source masks, known cameras, semantic labels (source-assisted). Exact already-generated e9 normal maps 0/+45, two new single-request 1254² generated depth inputs from the same exact 640² matte RGB screenshots. No reroll or selection. Black background, positive near/bright convention, no claim of true metric depth. No private original geometry, texture, truth image/depth/normal arrays, source masks or fitted candidate arrays redistributed. Inputs are newly generated gray images. The original HJT original asset is not included. [Q2/e9](../e9) contains exact original FBX acquisition, Blender source extraction and original actual generated normal-map workflows.

Four primary arms: A silhouette front, N generated normal-only split graph integration, D generated relative depth with positive affine gauge on actual training silhouette ray intervals only, C same split normal graph jointly anchored to D. Diagnostic A1 hull midpoint. Each arm has exactly the same common eligible visible pixels per cue camera. Same two observation views and fixed novel held poses. The original normal solver and actual source renderer are reused rather than reimplemented. Truth is only accessed after the candidate freeze. The source is an open layered face shell, candidates are visible point fields, not closed model or unseen geometry. Scope one known identity and oracle camera/masks, not deployment or all anime faces.

The gauge search report is not a calibrated metric observation. Positive map sign is predeclared; reverse sign is diagnostic only, not selected with truth. The post-freeze affine oracle estimate uses observed ground truth strictly for a diagnostic upper bound on a positive affine mapping, never candidate or held predictions.

## Reproduction (private)

Python 3.12, NumPy 2.3.5, SciPy 1.17.0, Pillow 13.0.0. CPU only. Existing Q2/e9 normal inference input and true source subset can be reproduced externally from its source acquisition script. This study's sanitized input adapter emits only masks, semantic labels, exact existing generated normal estimates, and camera metadata; no actual source normal/depth is accessible by the fit. All original source driver/lock bytes preserved under code/. Generated depth PNGs are fixed under inputs/. Public freeze receipt retains original actual joint digest, with only private local image paths replaced.

```bash
python run.py --workdir /private/new-e12-run \
  --e9-code /path/to/researches/Q2/e9 \
  --e9-run /private/previous-e9-replay \
  --source /private/private-head-subset-source-PI.npz
```

Previous e9 run must contain its private-dataset/observations, ai-stage/private-frozen and ai-multiview/private-frozen exact generated-normal outputs. `--prepare-only` validates exact imported observation and source hashes without refitting. Full optional runner checks all generated candidate array hashes and all measured numeric rows, excluding new run timing/paths. Stored results shown inside the notebook are the original actual experiment, not a fabricated rerun.

Relevant primary precedent: [MiDaS scale/shift-invariant inverse relative depth](https://arxiv.org/abs/1907.01341), [Depth Anything V2 relative versus separately supervised metric depth](https://arxiv.org/abs/2406.09414), [Normal Integration survey](https://arxiv.org/abs/1709.05940). This is a specific failure of one ImageGen-predicted grayscale image regime and one silhouette-only calibration, not an evaluation of trained monocular depth estimators.

An evaluator-only `code/posthoc_order.py` diagnostic and actual `results/exploratory-order.json` record the source-region rank and signs of adjacent true >5 mm depth steps. This is deliberately after the frozen experiment, not a new gate or fitted model. At +45° the main Face region raw rank is .031 and Face_Eye −.422; neck rank .575. Same-label strong local step sign agrees about 98.4/98.5% for depth-only, but the whole absolute depth is poor and across-label ordering is less reliable. This indicates potential relative local cue value, not a calibrated or always correct depth source.


Original source handoff manifest SHA256: `fb4868351ed0152b230894fc39ccee99793ce2b46faad4f15257695a7ef1d967`. The current executed reader notebook is maintained here; the current manifest verifies all archived files, including original source and measured results.

[Actual role-map preflight](role-map-preflight/README.md) checks the nine known role source crops and canonical generated normal/depth input pairs. All nine coarsely register; optical gradient disagreements and weak profile evidence remain. The following estimator extension uses the same known source and retrospective held views.

## Purpose-built local depth estimator extension

[Depth Anything V2 Small ONNX](predictor-extension/README.md) on the exact same two RGB views improves observed/near-held depth MAE from ImageGen 40.20/30.76 mm to 11.15/8.38 mm on the new common seven-arm support (6/6 gates). Joint predictor plus normals gives 11.08/8.31 mm versus normal-only 11.79/8.90 mm; it fails the separate required 10% benefit (3/5). Original five-arm support and prior result remain unchanged. Source has known camera, mask and semantic oracle inputs; all nine held views retrospective. Actual original CPU 2-thread model calls 2.529/1.949 s, 99,060,839-byte model, peak RSS ~398 MiB. Owner clean portable replay reproduced both inference and all four candidate arrays byte-for-byte, plus every measured row and frozen gate. One local known identity; no complete editable surface claim.
