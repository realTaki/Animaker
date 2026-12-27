# Q3: Actual curled hair — preserve observed gaps, but do not use the raw visual hull as a hair mesh

**Decision: preregistered acceptance FAIL (3/4 conditions passed).** The silhouette evidence favors preserving multiple observed intervals rather than forcing one continuous envelope; the tested multi-run voxel-to-mesh construction is rejected on topology/collision grounds. Neither reconstruction is an acceptable production strand asset.

## Real source and bounded question

An actual third-party Keqing Default model, public HJT catalogue item 10000042 ([catalogue](https://hjtstudio.com/gi/10000042), [source/rights notice](https://hjtstudio.com/sources)), was privately inspected. Source FBX SHA-256: `d81bf28408a687df95c607675b2253b09caa72c2447e1e9a062d319b7ee2b5da`, 1,329,024 bytes. The selected actual positive-side long curled hair tail below its jaw-level cut has 339 vertices/658 triangles, one open 18-edge boundary, Euler characteristic 1. A connected open mesh need not have a single occupied horizontal section. In 100 evaluated horizontal sections the source had 33 single-loop, 12 two-loop, 17 three-loop, 19 four-loop, 14 five-loop and 5 six-loop slices, all closed. Source tail was preflight-selected; this is one real part, not a population-level result.

Classical volume intersection recovers a visual hull, not arbitrary concavity: A. Laurentini, [The Visual Hull Concept for Silhouette-Based Image Understanding](https://ieeexplore.ieee.org/document/273735), IEEE TPAMI (1994). The narrow question is whether a single-run per-row simplification loses useful observed gaps, compared to respecting every observed run at matched reconstruction budget. This is not a claim of algorithmic novelty.

Actual source geometry was used solely to capture binary oracle masks from an isolated cut and evaluate held truth. The learner received six masks at known orthographic horizontal yaw angles 0°, 30°, 60°, 90°, 120°, 150°, pitch 0°, with fixed scale and camera. It did not receive source geometry, depth, textures, RGB or held images. Eight non-overlapping evaluation camera pairs were predeclared (yaw/pitch): 15°/0°, 75°/0°, 105°/0°, 165°/0°, −38°/20°, 66°/−25°, 118°/15°, −145°/−20°. Preflight views of the *whole* hair at 0/45/90/180° were known and are not held evaluation pairs. Mask capture uses exact pixel-center double-sided triangle rasterization. The setup deliberately removes full-character segmentation, pose and identity inconsistencies; it does not prove performance on AI-generated images.

A: replace every nonempty row by the closed interval between first and last observed pixels. B: keep all observed occupancy runs. Both backproject their six masks onto the same 3.5 mm lattice, with same 0.5 pixel allowance, intersect distance fields, extract surface using same tetrahedra, then Blender 4.3.2 collapse decimate to 1,200 triangles. Neither can reconstruct the source's open-root artist topology directly; both are closed solid proxies. No tuning or repair after held evaluation.

## Results

| Predeclared metric | A: one envelope | B: all runs | Criterion / outcome |
|---|---:|---:|---|
| Mean held silhouette IoU | 0.893366 | 0.922185 | +0.028819 ≥ +0.02 — PASS |
| Predicted fill inside actual source's between-run gaps (5,735 gap pixels) | 5,702 | 2,905 | −49.05% ≥25% reduction — PASS |
| Symmetric sampled surface RMS (10,000 deterministic area samples each, nearest-sample distances) | 9.120 mm | 7.119 mm | ≤1.05× A — PASS |
| Final triangles | 1,200 | 1,200 | matched |
| Final connected components | 1 | 26 | both must have 1 — FAIL |
| Final strict noncoplanar triangle crossing pairs | 0 | 115 | both must have 0 — FAIL |
| Final Euler characteristic | 0 | −102 | diagnostic |
| Mean absolute front-depth discrepancy in actual shared foreground | 14.332 mm | 11.132 mm | diagnostic |
| Mean absolute horizontal section component-count error | 1.85 | 1.05 | diagnostic; B includes not-all-closed extracted section graphs |

The topology conditions are one conjunctive gate; overall 3/4 gates pass, **not** a successful reconstruction. Both meshes were finite, indexed, with each edge incident to two opposite-wound faces, no unused vertices, no triangle area below 1e−12 m². Those checks alone miss B's severe fragmentation and crossings. Strict crossings here use an exact local triangle-interior gate and exclude shared-index neighbours, coplanar and tangent contacts; this is not a minimum-gap or dynamic collision certificate.

| Held yaw / pitch | A IoU | B IoU | Actual gap pixels | A false fill | B false fill |
|---|---:|---:|---:|---:|---:|
| 15°/0° | .9292 | .9329 | 735 | 729 | 500 |
| 75°/0° | .9302 | .9398 | 526 | 526 | 379 |
| 105°/0° | .8629 | .9004 | 724 | 717 | 341 |
| 165°/0° | .9120 | .9371 | 507 | 507 | 157 |
| −38°/20° | .8551 | .9038 | 756 | 756 | 358 |
| 66°/−25° | .9292 | .9396 | 539 | 539 | 364 |
| 118°/15° | .8323 | .8929 | 1,103 | 1,096 | 434 |
| −145°/−20° | .8961 | .9310 | 845 | 832 | 372 |

Every held camera improves both mask IoU and gap false-fill, yet visually A fills openings with a slab and B still has irregular triangular patches and merged curls rather than coherent tapered ribbons. A's clean connectivity is not evidence of artistic fidelity. B's better IoU is not acceptance.

Measured CPU/wall times on the same cloud host: mask-field + extraction A 10.231/5.609 s, B 10.454/7.208 s; decimation A 1.112/1.091 s, B 1.450/1.421 s. These are one paired run, not a speed benchmark.

**Post-hoc diagnosis of existing frozen raw meshes:** A was already one component and Euler 0 at 87,500 triangles; B was already 26 components and Euler −102 at 120,904 triangles. B consists of one 59,724-vertex component plus 25 small islands (14–60 vertices); decimation preserved the component count and Euler characteristic. Thus fragmentation was already present in the occupancy/isurface stage. Raw strict intersections were not evaluated; final strict crossings cannot be attributed exclusively to decimation. The diagnostic does not change preregistered results.

## Genuine AI-image observation (separate, unscored)

Only inspected actual training-side 0° and 90° neutral renders of the isolated hair tail were supplied to ImageGen, requesting a single four-panel consistent turnaround of the same shape at intended 0/45/90/135° angles. Genuine generated output retained several visible openings, cross-over motifs and tapering, but simplified the fine curls/ribbon shapes and the intended 45° panel appeared front-like. No real camera calibration of generated panels or hidden depth/3D correspondence is known; no use in mask-only fit, no calibrated accuracy score. It does not establish geometrically identical multiview observations.

## Evidence lineage and reproducibility

Locally locked preregistration before fit: 2026-12-27 21:46:40 UTC; protocol SHA-256 `a6fe426ccede7971857608724cbfbdce454b5473e7c082ab2052c840a9d6c36a`. Source-code SHA-256: raster `c14e4ba7a098787b0f9b6b89aa07a18525bd1eee4657df1f8a773dce6bd1fc5c`, fit `e54ac1cc7e1596bce5d6c420e9163a9cb12a0c40e0e6179de0cca6c82a195abd`, decimate `8796b6e8a9468df4fd922392685de1482214244224b845aef4d02594903eff30`, evaluate `a73b8efe8868dc53798c50397c06fa1d9dc3f039303caecbbde2d8334e420cc2`.
Frozen candidate and six mask/camera plus raw geometry/protocol provenance receipt SHA-256 `4463c69173ee0685fd58d6f13785e770a46490aae87d9bef83a6de946c497739`. Final A/B SHA-256 `a83f6f3faaa6c1119e619c31d85969831f677780045ac154ada50411a4d5ff56` / `5be1c1466f19dbb1c28f1017c2e1e4fd2b263e64bbea033f854e4e7878777e0e`. Actual result SHA-256 `51c5de28ee1bb3a40f087213870222eec2d23eb48397f4e9db9a17c7e89feb8c`. Separate AI-image digest `e6dd0aea0f8dbe737127beafaa4b6e8234d1e1af42a432e4417f624293de4322`. Independent QA verified five source hashes, exact FBX and actual selected cut, frozen fit observations/hash provenance, both actual mesh geometry gates, all six regenerated training mask XOR=0, every held camera and both candidate masks/IoU/gap/depth independently regenerated, and sampled RMS. Independent audit confirms overall prereg FAIL.

Only this source-free aggregate report is eligible for repository archival (subject to integration approval). The original third-party model, source-derived geometry, reference images, actual held comparison, generated AI image and raw masks remain private; no claim of public reproducibility without authorized equivalent input.

## Next research decision

Do not fit the production hairstyle by this volume proxy or repeat the same masks/thresholds. Treat multiple visible runs as *evidence constraints*, not prescriptive strand topology. A future separate real-source experiment could use a small set of persistent, editable root-to-tip ribbon paths, transverse width/thickness and explicit occlusion/negative-space constraints coupled across cameras; require actual coherent layer topology, independent intersection/shape/held-view checks rather than raw voxel-to-mesh promotion. Such a fit is not yet demonstrated by this experiment.
