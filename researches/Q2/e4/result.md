# Q2/e4 — Fixed-camera silhouette identifiability counterexample

**Controlled experiment result: all preregistered gates pass.** This counterexample establishes exact ambiguity for a nontrivial family of original surfaces under calibrated orthographic silhouettes; the corresponding internal 2D point observations can resolve that family's six known shape modes. It is not a character model or a population-level accuracy claim, and uses no proprietary, CC0, or exam-role geometry.

## Analytic hypothesis

Let \(D=[-25,25]\times[-20,20]\) mm and \(z=g(x,y)\) define a height graph, continuous, Lipschitz with constant \(L\), with \(g=0\) on the boundary. Orthographic image coordinates (ignoring the common scale and origin) are \(Aq+b g(q)\), \(q=(x,y)\). For a viewing direction making angle \(\vartheta<90^\circ\) to the frontal normal, \(A\) is invertible and \(\|A^{-1}b\|_2=\tan\vartheta\).

If \(\|A^{-1}b\|L<1\), the map \(q\mapsto q+A^{-1}b g(q)\) is injective: the distance between mapped points is at least \((1-\|A^{-1}b\|L)\|q-q'\|\). Its boundary is the original rectangular rim; by injectivity, continuity and the planar Jordan boundary, its image fills exactly that same bounded rectangle. Consequently the original projected domain is unchanged. Every surface in this parameter neighborhood has identical continuous silhouettes at these cameras, not merely a high IoU. Their depth and normals can still differ.

The six zero-boundary modes are \(\sin(m\pi(x+25)/50)\sin(n\pi(y+20)/40)\), with mode pairs (1,1),(2,1),(1,2),(2,2),(3,1),(1,3). The global bound combines component bounds \(L\le\sqrt{(\sum|\beta_{mn}|m\pi/50)^2+(\sum|\beta_{mn}|n\pi/40)^2}\). The same component bounds hold on each exact piecewise-linear right triangle by horizontal and vertical finite differences; the actual final Float32 triangle gradients were measured separately to avoid assuming exact arithmetic.

## Locked actual experiment

- Three independently authored deterministic coefficient trials A, B, C; A and B are opposite reliefs. A and B are the primary distinct-shape witness. The flat chart and opposite-relief witness are predetermined comparisons, **not inferred solutions or optimized on held data**.
- Fixed 25×25 vertices, 1,152 indexed triangles; actual GLB position/index readback exactly matches the emitted Float32-metre graph, one intentional open rectangular rim (96 edges, Euler 1).
- Seven training cameras: frontal, yaw ±45°, elevation ±35°, combined (30°,20°),(−30°,−20°). Six ordinary held: yaw ±50°, elevation ±45°, (20°,−30°),(−20°,30°). Four grazing held: yaw ±82°, elevation ±82°. All exact fixed orthographic cameras, 3 px/mm, 256², shared origin. No pose estimation or source rescaling.
- Actual triangles rasterized at pixel centers, geometric back-face culling, barycentric inclusion and maximum toward-camera depth, NaN background and actual triangle IDs. Binary-mask XOR and true depth error are separate. Emit standard GLBs and retain actual readback; 13 source/flat/witness/marker file instances (some physically equivalent witnesses).
- Six-mode mask finite differences ±0.05 mm on A's seven fit cameras. Binary raster masks are not generally differentiable; this is a finite-step numerical test corroborating the exact continuous proof.
- Nine predetermined grid vertex identities appear in all seven fit images, with independently generated exact 2D projected centers. Assume the shared XY template and marker identities are known. Fit only six height mode coefficients by linear least squares, exact 2D coordinates and a separate fixed-seed 0.25 px Gaussian-noise arm for every trial. No true 3D marker depth, held image, or target coefficient enters the solver. This is correspondence-oracle observability, **not a real RGB marker detector/tracker**.
- Freeze actual GLBs and training estimates before generating or measuring any held projections. Logical isolation on a deliberately known synthetic generator, not an externally secret source. No held retuning.

Protocol SHA256 4907ff8ed07b41137629783506d0fde4cf1d3aa61e83bdfa239d3721c959e299; original experiment source SHA256 8e0e0e653176b598e2bc1b35a8282ff71f3feb04099883f04f812e64785c49c6; actual joint candidate freeze SHA256 1b75fa5858ad6dbf3fa2edf3fd95af78b5115856f453ef2fe0b18b737c818652; final held-result SHA256 abfef7f9cc71fb900a9d4dfeea5f69034b40dea6ceb6257d404c27421dc244f1. Actual train phase took 7.9 seconds; complete run including fixed held evaluation took 16.0 seconds on one cloud CPU environment (descriptive, not speedup evidence). These are research provenance digests, not downloads or data releases.

## Actual results

The maximum analytic injectivity product across ordinary train/held is 0.676 for A/B and 0.560 for C. Their maximum actual decoded piecewise-linear gradient norms are 0.3154 and 0.2931 respectively. In all trials the frontal raster contains every one of the 1,152 actual triangle IDs, so missing source triangle visibility is not the explanation.

| Trial | Opposite relief true corresponding-height RMS (mm) | Front pixel depth MAE (mm), opposite | Ordinary held mask XOR, 6 views | Ordinary held common depth MAE (mm), opposite | Noisy oracle marker height RMS (mm) | Noisy oracle ordinary-held depth MAE (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 2.2990 | 1.8268 | **0** | 2.5744 | 0.04089 | 0.04308 |
| B | 2.2990 | 1.8268 | **0** | 2.5744 | 0.01846 | 0.01679 |
| C | 1.3491 | 0.9694 | **0** | 1.3660 | 0.03796 | 0.04338 |

For *every* trial, all seven training and all six ordinary held actual silhouette masks of the true, flat, and opposite chart are exactly equal; all binary finite-difference columns are exactly zero and mask rank = 0 at the tested step. The known-correspondence design has rank 6, condition 1.0000000000000007, and six equal singular values about 9.1654. Exact marker reconstructions have true corresponding-height RMS below 4.6×10⁻⁸ mm on actual Float32 meshes. All three noisy cases pass the preregistered ≤0.25 mm RMS threshold; this accuracy depends on the known model basis, known precise camera and correspondence oracle.

Four grazing held views violate the analytic guarantee and distinguish the ambiguous shapes in actual raster space:

| Trial | Opposite mask XOR across all four grazing views | Opposite common depth MAE (mm) | Noisy oracle mask XOR | Noisy oracle common depth MAE (mm) |
|---|---:|---:|---:|---:|
| A | 608 | 13.0243 | 22 | 0.2025 |
| B | 608 | 13.0243 | 10 | 0.0785 |
| C | 364 | 6.9103 | 17 | 0.2148 |

The near-tangent views provide new useful constraints but do **not** establish that silhouettes uniquely recover all six parameters under a wider view family. Depth MAE is conditional on common-visible pixels; geometry RMS and mask XOR report different failure modes. All actual graphs have positive triangle areas, 1,152 positive XY-oriented triangles, no orphans, nonmanifold edges, incorrect boundary degrees, opposing winding inconsistency or strict self intersections. This static open height-graph fixture is not a closed-volume, general contact, or animation assertion.

Every preregistered primary gate passed: injectivity ordinary, exact ordinary mask invariance, significant A/B true height and front depth difference, actual full frontal triangle visibility, rank-zero mask finite differences, six-mode oracle marker rank and depth accuracy, and actual physical topology. Secondary grazing nonzero XOR also observed. No acceptance rule was changed after seeing results.

## Consequence for later research

This is a constructive, independently authored fixed-camera counterexample, complementary to the camera-drift false-acceptance experiment and the earlier actual isolated iris result. It shows why perfect **calibrated** 2D silhouettes and seeing every triangle can still be insufficient for reconstructing depth. A shared low-dimensional semantic chart plus identifiable internal observations is one viable extra constraint, but obtaining stable true 2D correspondences from actual generated video remains a separate unsolved problem; an oracle marker experiment cannot establish that capability. Extreme camera directions help in this case, and must be evaluated as observations rather than guaranteed uniqueness.

No reference, game, role data, recovered character parameters, source assets, or exam acceptance are contained in this note.
