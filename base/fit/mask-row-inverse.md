# Experimental mask-only inverse patch fitting / cross-section check

Small CPU-only **research baseline**, not a complete hair generator or facial
anatomy model. The source and tests are independent of character assets and
target geometry. Dependencies: Python 3.10+, NumPy, SciPy (includes
`BSpline.design_matrix`); no renderer, GPU, downloaded models or credentials.

## API and provenance

* `mask_row_inverse.MaskView(mask, R, target, scale, name)`: 2-D observed
  positive mask, calibrated right-handed row basis [right, up, towards camera],
  world camera target, scale in pixels/world unit. Projection is
  x = W/2 + scale * dot(right, p-target),
  y = H/2 - scale * dot(up, p-target); image pixels are centered at i+0.5.
  This module rejects a cropped or empty mask; input must be bool or finite explicitly binary 0/1 or 0/255 values (arbitrary intensity/NaN rejected). Validated mask, camera and frame arrays are defensive read-only copies.
* `infer_frame(fit_views)`: world object center + height from four level
  cardinal observed masks (both signed X and Y right axes), no true mesh.
* `fit_patch(fit_views, validation_views, PatchConfig())`: cardinal
  row-envelope initializer; 26 editable continuous cubic B-spline controls
  (6 each center x/y, 5 each width/depth + fixed zero tip, 4 twist);
  43 normalized heights sampled along the monotone root-to-tip Z axis,
  min/max silhouette row support from calibrated level orthographic views.
  Softmax support and analytic derivative, finite-difference precheck,
  robust data loss, prior and twist smoothness; pitched validation cameras
  may be used, but must not duplicate fit poses. Choose a blend preserving
  the initializer unless held-*within-observation validation* improves by
  at least 0.01 mean mask IoU. Final unseen views are evaluation-only.
* `continuous_patch` / `tessellate_patch`: continuous control function +
  independently editable mesh (385 vertices, 756 triangles by default,
  32 axial rings ×12 sides, open root, single-vertex tip). Increase control
  expressivity only as justified by observability; do not substitute dense
  tetrahedral/triangle count for shape evidence. Width/depth control coefficients must be positive, all controls/coordinates finite, and the frame height positive. Config integers, positive tolerances, ordered finite blend grid, and bounded mesh/support budgets are checked before numerical operations. Shape supports/tessellation
  are separate from appearance, rigging, or hair-root attachment.
* `mask_section_topology.SectionObservation(view,known)`:
  observed binary positive pixels + optional per-pixel certainty; unknown
  or occluded pixels impose **no negative evidence**. All positive pixels
  must be known. Row topology diagnostic requires horizontal calibrated
  views with a fixed Z-up height. `inspect_sections(fit_observations,frame)`
  intersects unions of strips in each XY cross-section, with 3-neighbor-row
  union, conservative pixel+grid slack, component-area threshold and repeated
  nonparallel known gap witnesses (two directions separated ≥30°, ≥3 adjacent
  heights by default). Return an unsupported-single-section warning or
  explicit inconsistent/empty/unobserved/clipped status. It does not return an
  invented branch mesh. Use this check before promoting a single-section
  candidate even when aggregate IoU improves.
* `fit_patch` does **not** accept unknown/occluded source rows as negative
  silhouettes: repair masks, isolate a part, or implement a separate
  visibility-aware fit first. The topology diagnostics accepts explicit
  unknown pixels. Missing or cropped cameras and inconsistent masks are not
  ground truth. No claim of unique inverse geometry.

## Mathematical example

Let S_z be the object cross-section at fixed world z. If S_z is connected,
its image under any continuous linear horizontal projection is connected:
an interval (possibly a point). Two separated positive runs with a verified
empty interval at that same height cannot be reproduced by a model in
which S_z is always connected, under complete isolated opaque projection.
A tapered one-section parametric class therefore cannot represent a
confirmed fork at that height, irrespective of polygon count. The finite
grid and mask diagnostic is a **conservative practical heuristic**, not a
proof that observed semantic boundaries are true geometry: open/single-sided
surfaces, self-occlusion, missing/unreliable labels, unknown cameras,
geometric aliasing and AI image inconsistency can invalidate the premise.
A negative result is also inconclusive. The known-mask contract uses finite binary data and rejects positive pixels marked unknown; integer grid sizes, finite tolerances and grid budgets are checked. Next model class: track repeated
cross-section candidates across height, hypothesize a branch DAG and
enforce parent-root and tangent continuity. Fit branch widths/centers from
positive and negative interval constraints, compare with a strong initializer
and same held protocol/complexity budget; keep simpler candidate unless
training-validation acceptance shows genuine improvement.

## Independent synthetic tests

Run from the repository root:
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v base.qa.test_mask_row_inverse base.qa.test_mask_section_topology
```
Test truth is procedurally created during tests, without external assets or
role parameter values. The connected tapered-patch test uses independently
deformed, higher-resolution continuous geometry as ground truth; held six
views IoU 0.90069 → 0.94642. Validation-only selected 0.75 blend; a complete
optimizer update was worse on val. Fork ground truth is a separate analytic
union-of-circles shape: connected control gives zero robust disconnected
rows, true fork gives 16 adjacent confirmed heights. The tests distinguish
a deliberately masked/unknown stripe, a single-view conflicting gap,
empty-vs-unobserved and contradictory known-empty-vs-positive observations.
Additional malformed-input tests reject unknown/non-binary/NaN masks, invalid frames, nonfinite samples, nonpositive width/depth, invalid configurations and oversized grids. Extreme camera projection is checked for finiteness, offscreen samples are kept unknown before integer conversion, and large row-dilation radii use an exact bounded all-row shortcut rather than allocate a physical-scale kernel. No result demonstrates generality to full hair, head, uncalibrated images,
perspective cameras, or artist-approved final models.
