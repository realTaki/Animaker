# Source-camera calibration and validation

AI-generated turnarounds and multiview sheets often have yaw drift, duplicated panels, or subtle pose inconsistencies. Notably, a camera adjustment that improves sparse 2D landmark reprojection can sometimes make silhouettes *less* consistent across views—so it helps to check both landmarks and silhouette consistency before committing a shared camera change.

For unsupervised 8-view sheet auditing (flip detection + leave-one-view-out visual-hull yaw calibration without manual landmarks), see [Q1/e4](../../../../researches/Q1/e4/README.md). The landmark + visual-hull workflow below applies when calibrating turntable videos or feature-tracked sequences.

For a turntable **film**, [`turntable_angles.py`](../../../../base/fit/turntable_angles.py) follows marks and solves all frame angles automatically. It assumes an upright axis and a still camera, needs the direction of the turn and any jump in the film from you, and marks frames without enough visible features as untrusted (measured in [Q1/e5](../../../../researches/Q1/e5/experiment.ipynb)).

## 1. Audit coverage and track persistent features

- Record basic conventions: handedness, scale, image origin, projection (orthographic vs. perspective), and nominal yaw order.
- Check for coverage gaps, direction reversals, duplicate sides, and apparent expression/hair changes before fitting.
- **Landmark choice**: Silhouette extrema are moving tangent points. Prefer fixed interior features as landmarks. Track rigid interior anatomical features (eyebrow terminals, nose tip/ink, lip corners, ear cartilage marks) using forward/backward checks, and drop tracks that drift onto outer silhouettes or across occlusions. Deduplicate clustered tracks on the same small feature so each feature counts once in the solve.
- Label occluded features and hidden regions as unknown so only observed evidence contributes to the objective.
- **Plan the split before fitting**: Choose spaced training angle bins, reserve whole contiguous angle bands with guard angles, and hold out a separate marker class or cluster. An excluded marker can still use its own training-view observations to estimate its 3D location while staying independent of the camera fit.

## 2. Compact orthographic orbit model

For an approximately orthographic single-axis turntable with shared scale `s` and origin `o`, model landmark `j` in frame `i` as:

    p_ij = o + s * Pi * Q * R_y(theta_i) * X_j + e_ij

where `Pi` projects to 2D image coordinates, `X_j` is the shared 3D rest position, `R_y(theta_i)` is the yaw rotation, and `Q` is a constant axis tilt. Fix front phase, scale, and origin as gauges. (If perspective distortion or object articulation is visibly strong, use a perspective or articulated model instead.)

Separate rigid extrinsic pose (rotation/translation with fixed lens) from intrinsics and framing (lens or orthographic scale and principal-point shift with fixed pose). Start with dispersed stable landmarks in the actual posed asset, inspect conditioning and bound hits, and keep plausible camera-uncertainty bands. Retain the selected source/crop, camera matrices, pose/frame, object membership and landmark identities together. Rebaseline both candidates whenever that alignment contract changes. This isolates residual changes due to shape editing from those due to camera compensation. The [Blender Agent Studio camera fitter](https://github.com/ifBars/blender-agent-studio/blob/3f4fc0a26825806beee455b7831ca56b3b70f045/plugins/blender-agent-studio/skills/blender-asset-validation/scripts/fit_reference_camera.py) illustrates separately bounded pose/framing modes and independent landmarks; Supply visible correspondences and independent checks of camera consistency to use this bounded alignment effectively.

Useful nested candidates to compare:
1. Nominal / existing yaw with fixed upright axis.
2. Small, smooth periodic yaw correction with bounded sparse phase controls.
3. Optional single constant axis tilt `Q`. A shared tilt is more stable than per-frame roll/pitch, which tends to fit noise.

Use variable projection (solve `X_j` by weighted linear least squares inside the outer camera solve) with robust residuals, balanced per-region weights, and held-out views + excluded landmark classes for validation. Check conditioning and region diversity—a well-conditioned cluster on a single ear still leaves overall head pose poorly constrained.

Report source-marker reprojection separately for:
- camera-fitting markers at the held angle views;
- excluded marker tracks at those same views, reconstructed from their training observations under the candidate camera;
- each body region, alongside the pooled error.

## 3. Independent silhouette consistency check

Before updating a role's shared camera registration, check whether the candidate cameras also improve (or preserve) geometry-free silhouette consistency on held-out views. Evaluate with source silhouette masks kept separate from the camera-selection step, and apply the same mask extraction, known/unknown regions, unit scale, view list, and reconstruction settings to every candidate:

- For an upright orthographic orbit, each occupied mask row defines a horizontal slab `l_i(y) <= n_i · (x, z) <= r_i(y)`. Intersect training half-planes per height row (omitting unknown/occluded rows) and project the resulting convex support polygon into held views. (Use a general visual hull when pitch or perspective is present.)
- Compare left/right signed boundary errors and worst views across macro-regions.
- A visual hull constrains occupancy. Concave eye, mouth, and ear geometry benefits from additional observations.

**Decision rule**: Accept a candidate calibration when it improves held excluded-marker error and preserves or improves independently held silhouette consistency across the important regions. When the two checks disagree, keep the prior camera and record the negative evidence. Setting the thresholds before the comparison keeps this decision consistent.

- **Why both checks matter**: In `Q1/e1` (Pilot turnaround), a smooth yaw correction improved held landmark reprojection yet degraded held silhouette support across every macro-region (`3.358 -> 4.370 px`), catching a misleading camera shift before it corrupted the 3D fit. The corrected angles were set aside. Adding a shared tilt brought no further gain in held marker accuracy.

## 4. Sensitivity and missing-view diagnostics

- Perturbing a single view's yaw against the fixed training visual hull gives a quick local sensitivity measure (pixels of contour shift per degree).
- Remaining silhouette residuals can come from inaccurate masks, camera registration, source inconsistency, or a restrictive occupancy model. Sort out which of these is responsible before treating the residual as non-rigid shape.
- If a rear oblique view only shows an ear with no other landmarks, keep its angle low-confidence and prefer a new, clearer reference view with several distinguishable features.
- For near-repeated front poses at the start and end of a loop, short-baseline direct patch matching helps distinguish accumulated tracking drift from genuine start/end inconsistency.
