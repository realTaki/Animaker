# Q3: Real strand camber — calibrated image normals did not improve held geometry

**Decision: preregistered incremental hypothesis FAIL.** In this separate actual individual strand, the silhouette-only control already met the absolute shape, topology, and smoothness thresholds. Adding highly reliable calibrated image-visible normals improved fit-time normal agreement, but worsened held 3D shape and silhouette. Both produce smooth coherent tapered geometry; neither demonstrates complete visible source likeness or a general full-hair workflow. This is a negative result even under ideal controlled lighting, not proof that image normal or ridge cues can never help.

## Real source and bounded question

Actual Keqing Default model (HJT [item 10000042](https://hjtstudio.com/gi/10000042), [source/rights notice](https://hjtstudio.com/sources)), original private FBX SHA-256 `d81bf28408a687df95c607675b2253b09caa72c2447e1e9a062d319b7ee2b5da`. Different actual connected ribbon from both preceding full-tail and longest distal studies: preflight isolated dependent cut selected the second-longest lower ribbon at visible row235 from old 0°/90° source render evidence. Source cut has 38 vertices, 64 triangles, ~108.53 mm vertical extent. It is a deliberately selected easy single strand; no causal numerical comparison between this source and prior different source strands. The prior strict negative results retain their original status.

Classical calibrated photometric stereo: R. J. Woodham, [Photometric method for determining surface orientation from multiple images](https://www.cs.ubc.ca/~woodham/papers/Woodham80c.pdf), Optical Engineering 19 (1980), DOI [10.1117/12.7972479](https://doi.org/10.1117/12.7972479). We test the value of known-light estimated surface orientation as a practical additional cue within a fixed editable parametric ribbon, not claim a new photometric algorithm.

Six new calibrated horizontal training yaws: 10°, 40°, 70°, 100°, 130°, 160°, pitch0. Actual real mesh rendered with neutral diffuse material; each fixed camera has a binary silhouette and nine **8-bit grayscale actual views under different known directional lights** (54 images). Linear intensity I=.1+.85 max(n·L,0), smooth geometric normal, same background and camera, no shadows/speculars or real artist texture. Derived normals use only quantized observed pixels and independently known light vectors; no true source normal array, depth, XYZ, shape labels, or hidden geometry used in fitting. 905/905 eligible interior pixels retained (210/222/163/87/71/152 per camera) by rank, condition, unit-length and intensity reprojection quality gates; mean intensity RMS ~.0012 per view. This is an intentionally ideal known-light controlled upper-bound study, **not** evidence that unknown-light AI images or videos yield equivalent normal observations.

## Matched candidate design

Both A (six actual masks only) and B (same masks + the derived 905 image normals) have identical independent authored 29 control starting geometry (byte-identical), bounded cubic B-spline centerline, width and transported roll; open root, thin-lens signed camber cross-section, positive interior and one apex. A's input does not read image-light observations or derived cues. A frozen before B; independently initialized, same 65 maximum TRF optimizer evaluations, exact same static geometry budget 161V/312T (21 stations, 8 section points). This is 4.875× source's 64 triangles and one deliberately reduced sampling budget, not a density optimization or global model. Both optimize actual candidate plane-section reprojection to mask; B additionally matches image-observed visible orientation at actual candidate ray intersection, including a penalty for missing intersections, with the predeclared fixed weight and no held supervision. The optimizer and regularization are the same, but actual iterations/time differ because convergence and B's normal calculation cost differ.

Actual A: 21 optimizer evaluations / 514 total calls, 5.213 s wall / 5.205 s CPU; B: 23 / 545, 10.140 s wall / 10.072 s CPU (same cloud system, one paired run, not a general efficiency benchmark). Train mask reprojection RMS 10.012 px initial → A .365 / B .596 px. A train silhouette IoU .879–.977, B .880–.963. Both frozen before actual novel held source data captured.

## Actual held test

Six fresh held yaw/pitch cameras: −12°/14°, 48°/−20°, 94°/11°, 146°/−9°, 174°/23°, −115°/−21°. Distinct from previous source train/preflight/held pairs; same isolated real part and actual true fixed camera/scale for both candidate and source. Mean shared-foreground depth MAE and symmetric 10k deterministic area-sampled nearest-neighbor approximate surface RMS use actual source geometry only at evaluation, not fit. Actual gap count zero in all held cameras, unobservable for one selected strand; cannot certify multi-strand negative space.

| Predetermined endpoint | A masks only | B masks + image normals | criterion |
|---|---:|---:|---|
| Actual held mean IoU | .950326 | .930619 | B ≥A−.015 — **FAIL** (−.019707) |
| Actual held minimum IoU | .902536 | .890258 | both meet absolute ≥.74 |
| Actual held shared-foreground depth MAE | .789670 mm | 1.013126 mm | B ≥15% lower — **FAIL** (+28.30%) |
| Symmetric area-sampled NN surface RMS | .694494 mm | .851127 mm | B ≥15% lower — **FAIL** (+22.55%) |
| B absolute shape | A already meets depth≤3.5 mm, RMS≤2.5 mm | B also meets | PASS |
| Recovered image normal angular error, missing=90° (after freeze) | 26.399781° | 21.870078° | ≥15% lower — PASS (−17.16%) |
| Candidate observed pixel coverage | .993370 | .992265 | B ≥.90 — PASS |
| Actual static topology | one component, Euler1, root8, apex8, 0 strict crossing/degenerate/nonmanifold/winding/unused | same | PASS |
| Sampled 21/41 station continuity | PASS | PASS | PASS |
| Actual visible source gaps | 0 | 0 | UNOBSERVABLE |

Four of seven mandatory numerical gates pass (absolute shape, topology, continuity, cue improvement); three comparative gates fail (depth, RMS, held IoU non-regression), plus gap not observable. Independent actual visual review found no clear incremental structure benefit and did not qualify complete source likeness. **Overall FAIL.**

| Held yaw / pitch | A IoU | B IoU | A depth MAE (mm) | B depth MAE (mm) |
|---|---:|---:|---:|---:|
| −12°/14° | .967508 | .912926 | .698 | .653 |
| 48°/−20° | .964076 | .951637 | .620 | .598 |
| 94°/11° | .928803 | .921804 | 1.171 | 1.127 |
| 146°/−9° | .902536 | .890258 | .797 | 1.494 |
| 174°/23° | .971177 | .953978 | .791 | 1.186 |
| −115°/−21° | .967854 | .953110 | .661 | 1.021 |

All six held silhouette scores decrease with B; depth improves in three angles but worsens in three, with larger losses. Both A/B static continuity: max true sampled tangent turn at render stations 8.264°/9.111°, independent 41-station fine turn 4.144°/4.557°, sampled max curvature×width .1783/.1271, positive widths, monotonic final taper and one true endpoint. Strict crossing gate excludes shared-index, coplanar and tangent contacts; not dynamic collision or continuous certificate.

Actual source/A/B true six-angle two-light boards show clean tapered coherent strands (strong improvement of method class over the earlier rejected voxel proxies, not a matched cross-source causal comparison). Source visible longitudinal convex/ridged surface is especially apparent around 48°/174° under counter-light, while both candidates retain flatter tube-like light response; B changes local front shading but does not recover the source ridge, and has small edge/width differences. The normal cue fit improves while held geometry worsens. Both fitted global thickness parameters reached upper bound .35; A signed camber negative, B positive. This is a diagnostic lead (restricted constant section family vs loss/coupling/optimizer), not proof of the precise cause. Separate post-hoc source-truth representation diagnostic is not part of this confirmed experiment, does not change its acceptance, and will not be reused as hidden fit data.

## Evidence lineage and independent verification

Protocol locally preregistered before observation capture/fit at 2026-12-27 22:14:25 UTC SHA-256 `01ba48db5e5d252be9808ccd11f11bcd2d7e693c3935704c8ca317b837c6221b`; all nine fixed source hashes verified. A mesh `af1c54e69b62417d177483ab2a6bec9ac314634fd37c623f06adcf6f92164fa3`, B `34ba361bc6e52fdd6ce37d69e7219172f603630304bef1329acd5572506122ba`; respective authored controls `68fee03f1878304d771a68bec2b951199da625acb5f3d32bb11850db0f675e3c` / `0344a1ca5d013a9a66bff0791b93333314f5750b65ae70f318bd95d379625d91`. Joint pre-held candidate/61 train observation, controls, cue, A-before-B and report freeze SHA `346e718443b9a4b3fda916b6bfca27a164a7748e31929c7cc5de5cdc9f95889d`; true selected source digest `e69f61da300ccd9ae4c81abdca6422d852b835c60dd0886289e37b17fd9eb5b1`; actual held result `268dd9f3c71a5b0b868a1ff178e5c89cfcc96a226699c8eafba4ae20f6ae7174`.
Independent QA before held confirmed all 61 input observations/camera, candidate/control/provenance hashes; six mask and 54 lighting images independently re-rendered byte-exact after PNG decode. All 905 image-cue pixels and normals recovered independently from PNG via pseudoinverse (maximum difference 9.5e−16); actual same initial control geometry, 312T, explicit controls regenerate arrays bit-exact. Both topology/continuity gates independently passed. Final independent QA re-rendered all twelve candidate held and actual source projections separately, matched every paired IoU/shared/gap/depth value and independently recomputed 10k sampled surface RMS, 1,810 image ray visibility/normal angle results exactly. Reviewed six actual source/candidate views under both lights. Independently confirmed strict FAIL. No reroll, refit, threshold change or hidden normal/depth/mesh inputs.

**Recommended next decision:** preserve A as a scoped strong actual silhouette-only editable baseline in this simpler separate strand, not final artistic likeness. Reject B's incremental hypothesis on this task. Do not retune this held data. First diagnose the frozen section family representation and saturation; a distinct prospective richer cross-section family or independently reliable semantic ridge cue could be tested using fresh actual source/observations and held data. Known-light success would still not establish unknown-light AI-input usability. No production or full-cluster promotion.

This report contains only aggregate data, source attribution and reproducibility digests. No third-party raw/source-derived meshes, source images, textures, camera-by-pixel masks, fitted cubics, observed normals or rendered figures are included. Original source and all actual visual evidence remain private.
