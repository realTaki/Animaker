# Q3 actual hair: smooth cubic distal-strand reconstruction — partial evidence, not accepted

**Decision: preregistered overall FAIL.** The editable, continuously tapering real-geometry approach produced a visibly smooth, coherent single strand and passed the actual held silhouette, static topology and sampled continuity gates. It did **not** meet the true held depth or surface-distance gates. The selected individual tip provided no meaningful observable held negative-space gap, so that gate is unobservable. No production or multi-strand promotion.

## Real source and method

Same private actual Keqing Default (HJT item 10000042, [catalogue](https://hjtstudio.com/gi/10000042); [source and rights notice](https://hjtstudio.com/sources)). Original FBX SHA-256 `d81bf28408a687df95c607675b2253b09caa72c2447e1e9a062d319b7ee2b5da`. The former real full-tail visual-hull test was rejected (regular one-run envelope loses gaps; all-run hull fragments and crosses). This separate follow-up deliberately isolates the lowest continuous tapered strand by an explicit height selected from six inspected training masks. The private source cut produced three components; the longest distal one selected contains 49 vertices/80 triangles, Euler 1, one open root boundary of 16 edges, zero measured strict triangle crossings. Selection was not blind; the study tests one small easy real region and not the full curled cluster. Source geometry is used only for observation capture and independent evaluation. No original source vertices, textures, hidden depth, control sequences or mesh are used by the fitting solver.

Six actual neutral isolated source binary masks, fixed orthographic training yaw 0/30/60/90/120/150° at pitch 0°, are the only fit observations. At each selected horizontal image row, triangulate a 3D centre by known camera horizontal projection of the observed pixel centroid. Initialize width/roll by a jointly observed width projection model and smooth angle path; run one bounded nonlinear robust least-squares solve over **29 editable parameters**. The independent authored geometry is a clamped cubic B-spline centerline (7 x and 7 z controls, y fixed by observed root/tip), cubic positive width and roll splines, a rotation-minimizing transported thin crescent/lens cross-section, and one true endpoint vertex. Smooth root normal transition from the explicit horizontal cut to actual tangent, no view-dependent geometry. Sample 41 stations including tip and 12 section points; open root ring. Cross-section coordinates (u=w\cos\theta, v=w(c\sin^2\theta+h\sin\theta)) with jointly fitted global thickness and camber. The fit projects actual candidate triangle-plane intersections into each of six calibrated masks, matches extents and observed foreground run centres, penalizes predicted coverage of observed gap centres, regularizes second differences of path/width/roll. No new per-view shape and no post-held retuning.

## Held data and quantitative gate

Six fresh held pairs were locked before fit and actual held capture: −24°/10°, 42°/−12°, 78°/17°, 132°/−18°, 170°/8°, −102°/−15°. They are distinct from the earlier source full-tail preflight/train/held views; still one selected source asset, not population generalization. Both source and candidate are actually projected from the same independently fixed orthographic camera and common framing. Shape metrics use the actual true source mask, shared-foreground depth, and deterministic approximate symmetric area-sampled nearest-surface RMS (10,000 points each). No original image RGB used for geometry fit; smooth neutral color and clay are visual diagnostics, not measured shading accuracy.

Single actual solve: 25 nonlinear optimizer evaluations, 6.836 s wall/6.760 s CPU including train raster readback; 23 sampled training rows. Train continuous projection residual RMS 3.492→0.139 px. Six actual train mask IoUs 0.618–0.775 initially → 0.941–0.957 finally. This is supervised fit, not independent acceptance.

| Predeclared gate | Actual result | Outcome |
|---|---|---|
| Held mean IoU ≥.82 and min ≥.74 | mean .933585; min .900791 | PASS |
| Held mean shared foreground front-depth MAE ≤3.5 mm | 4.042 mm | **FAIL** |
| Symmetric 10k sampled surface RMS ≤2.5 mm | 2.794 mm | **FAIL** |
| True observed gap false fill ≤50% if ≥40 gap pixels | 0 observed gap pixels across six | **UNOBSERVABLE** |
| One connected open-root mesh, incidence/winding/strict crossing/true taper gate | 481V/948T, Euler1, 12-edge root, single apex 12 faces; zero strict/nonmanifold/degenerate/unused | PASS |
| Sampled centreline and transported section continuity | max angle 6.044°, p95 6.021°, max roll step 6.031°, min adjacent width-axis dot .98736, max curvature×width .67508, positive and monotone distal widths to zero | PASS |

| Fresh held yaw/pitch | IoU | Actual depth MAE (mm) |
|---|---:|---:|
| −24°/10° | .920049 | 1.352 |
| 42°/−12° | .935105 | 1.315 |
| 78°/17° | .941727 | 3.832 |
| 132°/−18° | .900791 | 6.541 |
| 170°/8° | .958941 | 7.139 |
| −102°/−15° | .944896 | 4.070 |

3 of 6 numerical gates pass, 2 fail and 1 cannot be tested. Source and candidate actual common camera render boards display smooth coherent curve and narrow genuine tip instead of the former full-tail hull's lumpy slab and fused folds; both use actual geometric smooth normals and common light, not synthetic pictures. Source rounded surface/camber and rear/inside shading still differ; the high 132°/170° actual depth errors show that excellent silhouette alone did not recover the true hidden surface in this selected case.
Geometry controls 29, final 481 vertices/948 triangles; the original 49V/80T is much smaller. The fixed 41×12 sampling is a proof-time resolution (11.85× source triangles), **not a claimed optimal mesh budget**. The control mesh remains editable, but low-density render quality must be independently tested. The candidate is a tiny strand only, not an AAAA hair or character asset.

## Reproducibility and rights

Protocol frozen 2026-12-27 22:02:46 UTC, SHA-256 `35a68a5dba4731800230d32c7b4a8859a69050186485a40493918455e69b0916`, exact source manifest `1337dcf2931adc7c477c2fddb268fcc6e3b6d89e3493ec7f10e294b0f512e0f8`. Before any fresh held capture, frozen actual mesh/controls/train provenance receipt SHA-256 `f2bdd01c7ea149779edcf74cc105c7e6bf0a9a66c70b783462deea6182417e27` at 22:03:44 UTC. Actual mesh SHA-256 `5f01ddc5938f3a25ece9074db1a454eb7df461223d692152d005243e645f619e`; actual authored controls `9ab6284e997b721260ea783528806a357508e2e4f958f87c255da1280d99ba8d`; result SHA-256 `f562360752bd330e94822ff4292b678961b342ab30428924cb1ae9b052ac185b`. Source cut SHA-256 `ff7331a3de0a399001a0b817b833a62b5c55843c37a725bd7a6dca2d97aa4aad`. Independent QA pre-held independently checked all six prereg references, all fit observation/control/mesh hashes and original NumPy 2.3.5/SciPy 1.17.0 geometry regenerated bit-exact, one-component/Euler1 physical manifold with true 12-edge root and apex, zero strict crossings and actual smoothness metrics. Independent final QA also regenerated all six true training masks (XOR=0), independently rendered all six actual source/candidate held pairs and matched every IoU, shared foreground, depth and gap count, and recomputed the deterministic sampled RMS exactly. All six source/candidate color and clay rows were independently inspected. Reviewer confirmed the smooth coherent S taper and convincing broad morphology, but at 132° the inner twist has a sharper dark triangular transition than source, at 170° the rear reads as a flatter leaf rather than the source’s swollen/ridged camber, and root-lip/tip differences remain. Certified smooth editable proposal only, not complete visual likeness; strict overall FAIL. No refit or retune.
No original source image, mask, raw mesh, fitted role controls, source coordinates, rendered board, textures or any other third-party art data included in this aggregate file. Private technical research only.

## Next action

Keep this actual candidate as evidence that an explicitly transported thin ribbon can avoid the volume-mesh failure mode. Do not promote as an accurate or efficient character hair reconstruction, or proceed directly to full multi-strand fit. A distinct future study can ask whether observable ridge/crease/side semantics or known lighting constrain signed camber beyond silhouettes with independently frozen observations/held cameras; determine whether those observations are reliable in genuine AI reference images. A same-control sampling-resolution study could test whether visually smooth output can approach source-scale cost without fitting again; it must be separately predeclared, not a retroactive repair of failed accuracy.
