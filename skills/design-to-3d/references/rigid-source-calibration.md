# Validate source-camera calibration before fitting new shape

Estimate cameras and identify persistent features on generated turntables. A camera change that
reduces feature reprojection error can make the same source's silhouettes
*less* consistent. Validate these two observations independently before changing a
role's shared geometric registration.

## Freeze observations and splits

- Preserve the source identity/hash, frames, handedness, common metric or
  normalized scale, image origin, camera projection, existing pose convention
  and prior angle intervals. Estimate angle from observed evidence.
- First audit actual coverage, front/back, both side identities, motion
  reversals, apparent expression changes and garment/hair blockage. A projected
  silhouette extremum is usually a moving tangent point. Identify rigid landmarks
  separately from changing brush highlights and occluding eyelids even when local
  optical flow persists.
- Choose reasonably spaced training angular bins, whole reserved bins with
  guard angles, and a separate class/cluster-level marker holdout *before*
  fitting. A whole independent marker may still have training observations for
  estimating its 3D location while keeping it independent of camera fitting.
  Reused bins from one clip serve as regression checks. Preserve the frozen held roster.
- Identify actual semantic image features (for a head, independent eyebrow
  terminals, a visible nose ink feature, lips, ear cartilage marks). Use small
  manual or measured extraction regions; track actual image locations with
  forward/backward checks, visible-interior masks, a local image consistency
  measure, and a minimum angular baseline. Reject paths at source occlusion or
  region changes, including tracks that drift to an external silhouette. Inspect
  source overlays before solving. Deduplicate overlapping near-identical tracks
  rather than counting multiple seeds of one feature as independent evidence.
- Assign visibility, quality and support per observation and per feature class.
  Mark hidden depth and absent landmarks unknown. Distinguish garment and body
  boundaries. Carry source correspondence and mask uncertainty into the fit.

## A small, identifiable camera comparison

For an approximately orthographic single-axis orbit, use one shared source
registration. Set the front phase and scale/origin as gauges. A useful reference
model for marker j observed in frame i is

    p_ij = o + s * Π * Q * R_y(θ_i) * X_j + e_ij

Here Π selects the two image coordinates, X_j is an unknown *shared* point
in a rest coordinate frame, R_y is the common-axis rotation,
and Q is one constant orientation of that rotation axis in camera
coordinates. A constant initial 3D orientation can be absorbed into the unknown
rest coordinates, leaving absolute unknown-head orientation unidentifiable under
this gauge. Use the sign convention of the
existing source registration. This model is conditional on orthography and a
fixed axis; a visibly varying perspective lens or object articulation needs
an explicitly different, independently checked model.

Compare nested candidates, without a role mesh:

1. Existing yaw and fixed camera/axis.
2. A small, smooth periodic correction to yaw with bounded, sparse phase
   controls; keep the initial phase gauge and require a valid continuous
   turn with shared shape and smooth phase.
3. Optionally allow one fixed tilt of the rotation axis, not arbitrary roll
   or pitch per frame.

At each candidate camera, estimate each point from its eligible **training**
observations by weighted linear least squares. In the outer camera solve,
variable-project those nuisance points, use a robust residual, confidence and
feature-class/track-balanced weights, and explicit bounds/smoothness. Account for correlations between frames. Check rank/conditioning and feature visibility; a cluster
of points on one small ear can yield a numerical full-rank fit without
providing meaningful independent camera observability.

Report actual source-marker reprojections on:
- camera-fitting markers at held angular views;
- *excluded* marker tracks at those same views, reconstructed from their
  training observations under the candidate camera;
- each physical region rather than only pooled fit error.

Keep raw-pixel and normalized units explicit. Record per-view marker counts and
the contributing anatomical/part regions, solver success, actual matrices,
estimated corrections relative to the prior uncertainty, and changes under
leave-one-semantic-region sensitivity tests. Treat saturated bounds and wide sensitivity ranges as uncertainty diagnostics.
Record unobservable rear views explicitly.

## Independent silhouette veto, before any new role mesh

Use source silhouette masks that were *not* used to choose the camera change.
Apply identical mask extraction, known/unknown regions, registration units,
view rosters and geometry-free reconstruction settings to all candidates.

For a fixed-scale, upright orthographic comparison, a known occupied source
row supplies the strip

    l_i(y) ≤ n_i · (x,z) ≤ r_i(y)

where n_i is the horizontal projection direction. Intersect the applicable
training halfplanes at that height to get a convex support polygon; check empty
rows. Treat boundaries behind hair/clothing or unavailable source pixels as
unknown and omit their bounds. Project the same source-derived
support construction into the wholly reserved views. Compare observed
left/right signed boundary discrepancies, region-wise absolute error, missing
observations and the worst views. Use a consistently resolution-matched
general visual-hull implementation if the camera includes pitch/perspective,
for those projection families. A visual hull constrains occupancy; concave eye,
mouth and ear geometry requires additional observations.

A proposed calibration must improve held excluded-marker error **and** preserve
or improve independently held silhouette consistency across important regions.
Predeclare thresholds and stop conditions; preserve the prior camera and the
negative evidence when the gates disagree. An actual source-only investigation
found that a bounded smooth yaw correction improved independent semantic marker
prediction yet worsened held silhouette support in every measured macro-region.
The corrected angles were rejected. Adding a shared tilt did not improve held
marker accuracy further. This result motivates independent camera validation.

## Diagnostic uncertainty

A useful conditional diagnostic is to vary a single view's prior yaw interval
with the *same* training hull and record the resulting contour support
displacement (median/tail, raw and normalized pixels). This measures local sensitivity to one uncertain angle. Absolute error bounds,
confidence intervals and joint uncertainty require additional analysis. The remaining
silhouette residual can include inaccurate masks, camera registration,
source inconsistency or a restrictive occupancy model. Distinguish these causes before diagnosing
nonrigid shape.

Where several independent marker regions really are visible, optionally test
one additional bounded rigid camera correction at a held frame using only the
already reconstructed camera-marker points. Measure different excluded markers
after that fit. Report this observed-pose diagnostic separately from independent
angular validation; preserve a shared rigid model. At a near-repeated front pose, direct short-baseline patch
matching (no long flow chain), forward/backward error, photometric patch
agreement and one common rigid adjustment help distinguish accumulated drift
from repeat-view inconsistency. Assess intermediate-view rigid consistency separately.

Maintain a separate table of genuine missing directions/regions. A single
ear-only rear oblique view lacks independent multi-region pose constraints even
if many cartilage pixels track successfully. Prefer new, same-subject
registered references with a known camera or clearly persistent features at
both rear obliques/rear, or a controlled known-geometry exercise, rather than
fitting the same doubtful clip repeatedly. When new independent observations
are unavailable, retain the rejection and current calibration. Reserve fresh
observations for the next variant and assess fixed-light geometry separately.

## Reproducibility and validation of implementation

Keep actual marker/mask inputs, image overlays, measured camera parameters and
role-specific results in the authorized role workflow; shared documentation and
generic code uses role-independent inputs. Save exact source and roster
hashes, split decisions, observations, model bounds, actual camera matrices,
per-marker predictions and error summary, and the independent support test.
If extracting a reusable implementation, verify a role-neutral known rigid
synthetic sequence with explicit known camera perturbations, contradictory
landmarks versus silhouettes, occluded and missing supports, and ill-conditioned
single-region tracks. Known-shape fixtures test numerical recovery; evaluate generated unknown references
separately.

Evaluate sensitivity, decision coverage and actual reference data alongside the feature and silhouette gates.
