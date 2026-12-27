# Source-camera calibration and validation

AI-generated turnarounds and multiview sheets often have yaw drift, duplicated panels, or subtle pose inconsistencies. Notably, a camera adjustment that improves sparse 2D landmark reprojection can sometimes make silhouettes *less* consistent across views—so it helps to check both landmarks and silhouette consistency before committing a shared camera change.

For unsupervised 8-view sheet auditing (flip detection + leave-one-view-out visual-hull yaw calibration without manual landmarks), see [Q1/e4](../../../researches/Q1/e4/README.md). The landmark + visual-hull workflow below applies when calibrating turntable videos or feature-tracked sequences.

## 1. Audit coverage and track persistent features

- Record basic conventions: handedness, scale, image origin, projection (orthographic vs. perspective), and nominal yaw order.
- Check for coverage gaps, direction reversals, duplicate sides, and apparent expression/hair changes before fitting.
- **Anti-pitfall**: Silhouette extrema are moving tangent points, not fixed 3D landmarks. Track rigid interior anatomical features (eyebrow terminals, nose tip/ink, lip corners, ear cartilage marks) using forward/backward checks, and drop tracks that drift onto outer silhouettes or across occlusions. Deduplicate clustered tracks on the same small feature so one ear does not dominate the solve.
- Mark occluded features and hidden regions as unknown rather than forcing background/boundary penalties.

## 2. Compact orthographic orbit model

For an approximately orthographic single-axis turntable with shared scale `s` and origin `o`, model landmark `j` in frame `i` as:

    p_ij = o + s * Pi * Q * R_y(theta_i) * X_j + e_ij

where `Pi` projects to 2D image coordinates, `X_j` is the shared 3D rest position, `R_y(theta_i)` is the yaw rotation, and `Q` is a constant axis tilt. Fix front phase, scale, and origin as gauges. (If perspective distortion or object articulation is visibly strong, use a perspective or articulated model instead.)

Useful nested candidates to compare:
1. Nominal / existing yaw with fixed upright axis.
2. Small, smooth periodic yaw correction with bounded sparse phase controls.
3. Optional single constant axis tilt `Q` (avoiding unconstrained per-frame roll/pitch that overfits noise).

Use variable projection (solve `X_j` by weighted linear least squares inside the outer camera solve) with robust residuals, balanced per-region weights, and held-out views + excluded landmark classes for validation. Check conditioning and region diversity—a well-conditioned cluster on a single ear still leaves overall head pose poorly constrained.

## 3. Independent silhouette consistency check

Before updating a role's shared camera registration, check whether the candidate cameras also improve (or preserve) geometry-free silhouette consistency on held-out views:

- For an upright orthographic orbit, each occupied mask row defines a horizontal slab `l_i(y) <= n_i · (x, z) <= r_i(y)`. Intersect training half-planes per height row (omitting unknown/occluded rows) and project the resulting convex support polygon into held views. (Use a general visual hull when pitch or perspective is present.)
- Compare left/right signed boundary errors and worst views across macro-regions.
- **Why both checks matter**: In `Q1/e1` (Pilot turnaround), a smooth yaw correction improved held landmark reprojection yet degraded held silhouette support across every macro-region (`3.358 -> 4.370 px`), catching a misleading camera shift before it corrupted the 3D fit.

## 4. Sensitivity and missing-view diagnostics

- Perturbing a single view's yaw against the fixed training visual hull gives a quick local sensitivity measure (pixels of contour shift per degree).
- If a rear oblique view only shows an ear with no other landmarks, treat its angle as low-confidence or add a clearer reference view rather than overfitting the same noisy clip.
- For near-repeated front poses at the start and end of a loop, short-baseline direct patch matching helps distinguish accumulated tracking drift from genuine start/end inconsistency.
