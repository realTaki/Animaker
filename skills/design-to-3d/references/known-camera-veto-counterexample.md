# Controlled camera calibration: a false acceptance

This source-free method note records one independently authored synthetic
fixture. It is a numerical sanity check of camera selection under inconsistent
observations, not an anime modeling result or a role comparison.

## Frozen experiment

- One newly authored closed asymmetric solid, 1,106 vertices and 2,208
  indexed triangles; actual standard GLB readback matched index order and
  positions within 5.30e-6 source coordinate units, with Euler characteristic
  2 and zero edges of incorrect incidence. No external/CC0/character geometry.
- 72 known upright orthographic projections of the exact same indexed
  object. Actual source masks are triangle-rasterized silhouettes, and
  48 semantic points are evaluated on the actual piecewise triangular
  surface with 3D visibility ray tests. Nominal phase has deterministic
  smooth yaw jitter relative to truth. All scenarios use the same exact
  geometry, true camera sequence and silhouette masks.
- Three observed landmark scenarios: rigid markers plus small fixed-seed
  image noise; a single physical sector sliding on the surface; and three
  sectors with substantial surface-position drift. Moving a feature can
  change its true visibility, so marker counts need not match across
  scenarios. Both camera candidates use the exact same observations within
  each scenario. This deliberately models correspondence inconsistency
  without changing the solid or its outer contour.
- Fixed split: 32 training views, 12 independent selection/validation
  angles, 12 logically held final test angles, 16 angular guards. Half the markers
  in each of four sectors are excluded from the camera fit. The camera
  optimizer reads only training observations with unknown shared marker
  XYZ, seven smooth periodic yaw-control knots (each bounded to ±8 degrees; the interpolated curve
  itself is not a hard-bounded continuous-angle function) and robust
  feature/sector-balanced variable projection. No known marker XYZ, true
  yaw, or role mesh is supplied to the estimator.
- Compare nominal angles to this fitted yaw. The predeclared selection gate
  requires improvement of independent marker mean and median by at least
  0.05 image pixels, camera-marker mean not worse by more than 0.10 pixels,
  separate validation silhouette support mean not worse by more than
  0.15 pixels overall or 0.35 in any macro row region, and no additional
  empty support rows. The silhouette support construction intersects known
  training-mask strips at each height, then projects into validation
  angles. It is independent of the feature optimizer but is allowed to
  reconstruct its occupancy support separately for each candidate camera.
- Full source records and mask arrays are present before freezing, but the
  estimator explicitly masks to training and validation splits; the test
  metrics and truth comparison are computed only after the decision freeze.
  This is logical split isolation, not physically inaccessible test files. All three cases
  accepted the fitted yaw under that predeclared gate. No test-driven
  changes to the gate, dataset, fit, or decision were made.

## Actual held test

All errors below are measured on the 12 logically held test cameras. Angle errors
are degrees relative to the known true yaw. Pixel errors are source image
reprojection or silhouette-edge MAE; lower is better.

| Marker consistency | True yaw MAE, nominal → fitted | Excluded marker mean, nominal → fitted | Silhouette edge mean, nominal → fitted | Validation decision and truth |
| --- | ---: | ---: | ---: | --- |
| Rigid | 2.154° → 0.140° | 1.812 → 0.247 px | 1.465 → 1.252 px | Accept; true pose improves |
| One sliding sector | 2.154° → 0.804° | 2.337 → 0.866 px | 1.465 → 0.981 px | Accept; true pose improves but is biased |
| Three sliding sectors | 2.154° → 4.636° | 6.557 → 4.112 px | 1.465 → 1.212 px | **False acceptance; true pose worsens** |

The oracle true-camera support construction gives 1.204 px silhouette
error on the same test set; finite mask/raster/angle sampling prevents exact
zero. In the one-sector case, the biased fitted camera even has a *lower*
silhouette proxy error (0.981 px) than the true camera. A reconstructed
support envelope can compensate for camera error and remain visually close
in its observed views. Likewise, a camera fit can absorb coherent marker
motion into angle error rather than representing an unknown shape correctly.

The severe case establishes a counterexample to the sufficiency of
independent feature and silhouette validation when correspondence drift
and the unknown support shape can compensate together. It does not
invalidate the rigid or modest-drift results, and does not establish that
any particular source-video residual is true nonrigidity.

## Hypothesis for a future test, not a repaired score

A leave-one-sector camera sensitivity diagnostic was run **after** the frozen
choice, using only training observations: the maximum change in recovered yaw
was 0.35°, 2.72°, and 9.63° in the rigid, single-sector, and inconsistent
cases respectively. The inconsistent fit also reached two of its ±8° spline-knot bounds; interpolation reached
8.621° (the knot bounds are not an absolute continuous yaw-correction bound). These are observed warning signals, not preregistered decision
criteria, statistical confidence bounds or evidence that a threshold has
generalized. Do not claim that adding a new threshold made this test pass.

For a fresh independent comparison, predeclare calibration instability and
bound-saturation abstention criteria *before* generating new geometry, jitter,
noise seeds and angular splits. Compare decision coverage/false acceptance/true
camera error against the existing gate unchanged. Use real known-geometry and
unseen shape families where authorized, and preserve both accepted and rejected
trials. Unknown-shape generated references remain role evaluation evidence,
not known camera truth or a dataset to tune against. Until independently
validated, a camera correction with contradictory observations or inadequate
support should remain uncertain, preserving the prior calibration and seeking
new independently observed directions instead of fitting the same revealed
angles again.
