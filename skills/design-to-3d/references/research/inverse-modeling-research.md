# Research protocol: mapping imperfect multiview art to editable geometry

## Before an experiment

Check the [current research index](../../../../researches/README.md) and [open PRs](https://github.com/realTaki/animake/pulls), including their current heads, changed Q/e paths and actual source evidence. Coordinate one primary owner per active study. Use an existing method and measured artifacts when applicable; add a distinct matched comparison to the same current notebook rather than repeat an already completed run. Select whichever method performs best under the verified conditions, regardless of its authoring tool or agent.

## Scope and workflow setting

Animake studies AI-assisted reconstruction of editable, stylized anime heads and hair from one or two concept images expanded into multiview reference sheets (e.g., 4 or 8 views) or an optional 360° turnaround video. We evaluate aesthetic fidelity, 3D surface and normal accuracy, topology quality, editability, deformation, and practical modeling time along the quality–complexity Pareto frontier. Body, clothing, and full-character integration are later phases.

The target setting is a general AI agent assisting a designer:
- **Default**: AI image generation (static multiview sheets) + pure CPU computation (no training required).
- **Optional enhancements**: AI 360° turnaround video, and/or zero-training GPU inference priors (e.g., on Kaggle or local GPU) evaluated as controlled ablations alongside hardware, runtime, and memory cost.

Classical geometry, numerical optimization, learned depth/normal/correspondence priors, differentiable rendering, and hybrid methods are all eligible.

## Three evidence tiers

1. **Known-geometry benchmarks (HJT models).** Load actual game-character meshes locally (e.g., Lumine `10000007`, Ningguang `10000027`, Keqing `10000042`), render exact calibrated views, and inspect semantic components (open face shell, optical layers, brows, hair cap, side locks) and authored normals. Keep raw third-party binaries local and commit code, metadata, and aggregate results.
2. **Paired reference experiments.** From the same frontal anchor render of a known 3D model, compare downstream reconstruction using (a) calibrated exact multiview renders vs. (b) real AI-generated multiview sheets/videos, evaluated against the exact 3D ground truth. Treat AI view angles as nominal estimates and measure pose drift, flipped views, occluded/hallucinated surfaces, and downstream 3D error.
3. **Final blind evaluation characters.** Three independent character concepts (`tasks/pilot/`, `tasks/manju/`, `tasks/willow/`) serve as unknown-truth evaluation targets. Keep their reference inputs under `tasks/<role>/inputs/` with source notes and known view anomalies, and evaluate complete pipelines on observation metrics, physical checks, and artistic review.

Actual game-model and real AI-generated observations are our primary performance evidence; lightweight synthetic fixtures are reserved for unit testing and math sanity checks. Write repository documentation, research summaries, and figures in English.

## Mathematical motivation and baselines

Let `theta` denote one shared rest-space cage or parametric control vector, and `psi_i` the camera (and optional pose) parameters for view `i`. A practical inverse objective minimizes confidence-weighted robust reprojection residuals over *observed* silhouettes and visible semantic points/rails, plus smoothness and prior terms, while excluding occluded/unknown pixels from foreground/background penalties.

Two analytical diagnostics guide view-selection and camera experiments:
- **Angular coverage bound (planar convex section):** Intersecting tangent support half-planes of a circle of radius `R` with maximum angular gap `Delta < pi` gives outer Hausdorff error `R(sec(Delta/2) - 1)`, scaling as `O(m^-2)` for `m` uniformly spaced orthographic axes. With support error bounded by `epsilon`, outer excess is at most `(R + epsilon)sec(Delta/2) - R`, whereas inward mask errors can still cut true geometry even with dense views.
- **Camera-marginalized information:** For linearized residual `y = A dtheta + B dpsi + noise` with observation covariance `R` and camera covariance `C`, marginalizing camera uncertainty gives local shape information `S = A^T (R + B C B^T)^-1 A`. For correlated video frames, account for temporal correlation (block covariance or frame clustering) so adjacent frames contribute their independent information.

Recommended comparison baselines:
- Globally registered affine/template prior
- Visual hull / per-height view-cone intersection (occupancy support baseline)
- Editable semantic cage / layered ribbon solver (bounded robust least squares for smooth objectives; derivative-free COBYQA for discrete/nonlinear generators)
- Optional learned depth/normal/correspondence priors or feed-forward 3D coarse initializers evaluated under the same editable-output and runtime criteria

Match optional designer/generator-provided normal and depth maps to the same original RGB view and camera. Prefer frame-registered local normal slopes, relative-depth order and independent scale/offset anchors as separate evidence channels. [Q2/e12](../../../../researches/Q2/e12/README.md) measures RGB/silhouette base, depth, normal and combined constraints. Actual known-source normal-only [Q2/e9](../../../../researches/Q2/e9/experiment.ipynb) establishes a useful controlled starting point, with component gauges and layer seams still observable.

## Core research hypotheses (H1–H4)

- **H1 (View coverage & viewing-geometry auditing):** Under a fixed observation budget, wider/balanced angular coverage and unsupervised camera/flip auditing (e.g., `Q1/e4`) reduce 3D error compared with clustered, uncalibrated, or reversed samples. Test this with 2/4/8/16 view groups and a denser orbit, holding the held-out angles, mask/landmark sample counts, generator budget, and seeds fixed. At equal counts, compare evenly spread samples with clustered or reversed-time samples, and report saturation and regression.
- **H2 (Imperfect references & observability):** Under estimated cameras, occlusions, and conflicting AI panels, explicit valid/unknown masks and robust objectives separate fit-to-truth from fit-to-observation and prevent hallucinated geometry from corrupting visible surfaces.
- **H3 (Semantic topology & layered representation):** Test whether explicit semantic cages and independent flowing, layered hair pieces outperform pure visual hulls and single-surface disks on true surface error, hole preservation, and editable deformation at comparable triangle budgets. The [piece-first construction guide](../hair/layered-locks.md#hair-and-layered-strips) describes a practical authoring start; compare any recessed backing separately where coverage needs it. Earlier `Q3/e4` component results remain evidence for a particular decomposition, not a full hairstyle prescription.
- **H4 (Layered geometry vs. stylized appearance):** Separating bare face/eye/mouth/hair geometry from authored normals, stylized shadow thresholds, and ink lines improves held-view and held-light appearance while keeping geometry independent of the camera.

## Evaluation metrics

During **exploratory iteration**, iterate rapidly on component metrics and visual diagnostics. For **formal benchmark runs and paper tables**, lock held-out views and shared camera registration before scoring and report:
- **Complexity & cost**: authoring polygons (quads/triangles) vs. exported indexed triangles, plus hardware, wall-clock time, and peak memory. (Working full-character engineering target: 10–20k initial faces, refining as needed, optimizing toward <=60k when quality holds.)
- **Known-3D metrics**: symmetric area-sampled surface distance (RMS / P95 / max, normalized by head height `H`), normal-angle error, visible 3D landmark error, held-view IoU, hole false-fill rate, and signed contour error.
- **Physical & editable QA**: topology/manifoldness, strict self- and cross-part triangle crossings (`base/qa/strict_crossing_gate.py`), named one-control edit response, expression/blink clearance, and independent GLB reload.
- **Unknown-truth evaluation**: held-view signed contour/interior overlays, whole-form artistic review, clay vs. shaded comparison, and pose/lighting continuity.

For targeted thin/open features and layered hair modules already explored in the repo, see [orthographic patch fitting](../../../../base/fit/orthographic-patch.md), [surface observability](../../../../base/fit/orthographic-observability.md), [mask-row inverse fitting](../../../../base/fit/mask-row-inverse.md), [rigid source calibration](../inputs-camera/rigid-source-calibration.md), and the `Q1`–`Q3` experiment summaries in [researches/](../../../../researches/README.md).

Earlier negative results on thin and open features show why independent depth, contact, and correspondence evidence matters:
- The [HJT optical studies](../../../../references/hjt/optical-patch-experiments.md), [crease study](../../../../references/hjt/crease-experiment.md), and [negative iris result](../../../../references/hjt/iris-negative-experiment.md) illustrate the value of checking depth and contact independently.
- A [known-mesh marker ablation](../../../../references/hjt/iris-observability-followup.md), using oracle-assisted 2D identities, improved depth but still fell short of the rear-coverage and visible-row criteria.
- The [multi-axis domain experiment](../../../../references/hjt/iris-multiaxis-identifiability-note.md) used freshly sealed held angles and still missed the predeclared rear-pixel criterion.
- The [known-mesh hair negative study](../../../../references/hjt/hair-reconstruction-negative-method-note.md) suggests that a connected section or a single radial disk may be inadequate even at matched topology and face budgets. Its branch and cap candidates both fell short.
- [Actual normal integration, Q2/e9](../../../../researches/Q2/e9/experiment.ipynb): use reliable camera-space normal maps as local slope constraints, split across semantic/normal discontinuities, and anchor each layer’s depth before fusing into an editable surface. On the exact known Lumine camera and mask support, three generated maps reduced near-held common-visible MAE from 16.23 to 9.22 mm; coverage declined 2.52pp, and eye/neck layers and hidden surfaces still need geometric correspondences. The [normal-integration literature](../../../../references/README.md#normal-map-integration-and-visible-surface-reconstruction) guides more coherent multi-view fusion.

## Related literature & systems

The [actual 3D dataset catalog](../../../../references/README.md) lists complementary model sources, release contents and provenance. A good comparison keeps the game-style source sample and the independent AI-reference task distinct.

- **View selection & silhouette reconstruction**: [Lee et al., FG 2004](https://www.merl.com/publications/docs/TR2004-024.pdf) (on a 60-parameter PCA face, error decreases over K=1–5 and begins to flatten at K=4–5; the view count anime art needs is best measured empirically), [Shan et al., model-based bundle adjustment](https://www.microsoft.com/en-us/research/publication/model-based-bundle-adjustment-application-face-modeling/), [Haro (2012)](https://doi.org/10.1016/j.patcog.2012.02.029) on inconsistent silhouettes, [FisherRF](https://arxiv.org/html/2311.17874), and [COVER](https://arxiv.org/abs/2604.05259).
- **Normal/procedural optimization**: [SOAP](https://arxiv.org/abs/2505.05022) (multiview normals, landmarks, symmetry, Laplacian), [DI-PCG](https://arxiv.org/abs/2412.15200), [NNProc](https://doi.org/10.1111/cgf.70024), and [Differentiable Procedural Models (CGVC 2023)](https://diglib.eg.org/server/api/core/bitstreams/d8ce5734-2e13-44b2-899a-f328109476ec/content#page=1).
- **Adjacent generative & mesh systems**: [SV3D](https://sv3d.github.io/), [NOVA-3D](https://arxiv.org/abs/2405.12505), [SeparateGen](https://ieeexplore.ieee.org/abstract/document/11342401/), [MeshAnything](https://github.com/buaacyw/MeshAnything), [World Reconstruction From Inconsistent Views](https://lukashoel.github.io/video_to_world/), and the feed-forward / JEPA systems cataloged in [Q8](../../../../researches/Q8/README.md).

**Fast procedural instantiation is a separate benchmark.** [Omnigei's developer site](https://omnigei.com/#data) reports an officer/army example taking 2 min 51 s to construct from scratch versus 10 s with its tool, and describes 1,000 soldier instances. A [separate author post, preserved in a mirror](https://www.teapaw.org/codingcoop/status/2136671097676571116), reports a 64-byte recipe using a 5 MB shared library and generation in 25 ms after a 200 ms prompt step. These are developer-reported demonstrations. A plausible mechanism is a substantial library of procedural functions and assets reused through small configuration records and shared instances. Reusable controls and cached recipes make a good efficiency baseline within a known design space, measured separately from inferring an unknown editable anime head from contradictory novel references. Account for library development, visible quality, editability, held-view geometry, and instantiation time.
