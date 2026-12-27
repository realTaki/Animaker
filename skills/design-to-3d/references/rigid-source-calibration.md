# Validate source-camera calibration before fitting new shape

A generated turntable does not supply a calibrated camera, and visible brush
features are not necessarily persistent surface points. A camera change that
reduces feature reprojection error can make the same source's silhouettes
*less* consistent. Validate these two observations independently before changing a
role's shared geometric registration. This is a source-only diagnostic, not an
alternative model-fitting or beauty-acceptance procedure.

## Freeze observations and splits

- Preserve the source identity/hash, frames, handedness, common metric or
  normalized scale, image origin, camera projection, existing pose convention
  and prior angle intervals. Do not infer angle from timestamp alone.
- First audit actual coverage, front/back, both side identities, motion
  reversals, apparent expression changes and garment/hair blockage. A projected
  silhouette extremum is usually a moving tangent point, not a trackable
  physical landmark. A changing brush highlight or occluding eyelid must not
  be labeled the same rigid 3D point merely because local optical flow persists.
- Choose reasonably spaced training angular bins, whole reserved bins with
  guard angles, and a separate class/cluster-level marker holdout *before*
  fitting. A whole independent marker may still have training observations for
  estimating its 3D location, but those observations cannot determine the camera.
  Reused angular bins from one clip are regression checks, not independent
  new references. A late diagnostic cannot be used to reselect these held views.
- Identify actual semantic image features (for a head, independent eyebrow
  terminals, a visible nose ink feature, lips, ear cartilage marks). Use small
  manual or measured extraction regions; track actual image locations with
  forward/backward checks, visible-interior masks, a local image consistency
  measure, and a minimum angular baseline. Reject paths at source occlusion or
  region changes, including tracks that drift to an external silhouette. Inspect
  source overlays before solving. Deduplicate overlapping near-identical tracks
  rather than counting multiple seeds of one feature as independent evidence.
- Assign visibility, quality and support per observation and per feature class.
  Do not infer hidden depth, reuse an absent landmark or count a garment
  boundary as naked geometry. Source correspondences and masks remain
  uncertain even when a tracking implementation succeeds.

## A small, identifiable camera comparison

For an approximately orthographic single-axis orbit, use one shared source
registration. Set the front phase and scale/origin as gauges. A useful reference
model for marker j observed in frame i is

    p_ij = o + s * Π * Q * R_y(θ_i) * X_j + e_ij

Here Π selects the two image coordinates, X_j is an unknown *shared* point
in a rest coordinate frame, R_y is the common-axis rotation,
and Q is one constant orientation of that rotation axis in camera
coordinates. A constant initial 3D orientation can be absorbed into the unknown
rest coordinates. Do not present the orientation of an unknown head as
independently identified from this gauge. Use the sign convention of the
existing source registration. This model is conditional on orthography and a
fixed axis; a visibly varying perspective lens or object articulation needs
an explicitly different, independently checked model.

Compare nested candidates, without a role mesh:

1. Existing yaw and fixed camera/axis.
2. A small, smooth periodic correction to yaw with bounded, sparse phase
   controls; keep the initial phase gauge and require a valid continuous
   turn. Do not give every frame an independent angle or shape.
3. Optionally allow one fixed tilt of the rotation axis, not arbitrary roll
   or pitch per frame.

At each candidate camera, estimate each point from its eligible **training**
observations by weighted linear least squares. In the outer camera solve,
variable-project those nuisance points, use a robust residual, confidence and
feature-class/track-balanced weights, and explicit bounds/smoothness. Coverage
and local track quality do not justify counting correlated frames as
independent trials. Check rank/conditioning and feature visibility; a cluster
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
leave-one-semantic-region sensitivity tests. A bound reached by the optimizer
or a wide sensitivity range is evidence of uncertainty, not a confidence
interval. An unobservable rear view must remain unobservable.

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
unknown, so they cannot supply invented bounds. Project the same source-derived
support construction into the wholly reserved views. Compare observed
left/right signed boundary discrepancies, region-wise absolute error, missing
observations and the worst views. Use a consistently resolution-matched
general visual-hull implementation if the camera includes pitch/perspective,
rather than applying the upright section formula incorrectly. A strict visual
hull provides occupancy support, not concave eye/mouth/ear truth.

A proposed calibration must improve held excluded-marker error **and** preserve
or improve independently held silhouette consistency across important regions.
Predeclare thresholds and stop conditions; preserve the prior camera and the
negative evidence when the gates disagree. An actual source-only investigation
found that a bounded smooth yaw correction improved independent semantic marker
prediction yet worsened held silhouette support in every measured macro-region.
The corrected angles were rejected. Adding a shared tilt did not improve held
marker accuracy further. This is a methodological warning, not an estimated
shape, visual success, or evidence of a universal amount of source error.

## Report uncertainty rather than it becoming a sculpt

A useful conditional diagnostic is to vary a single view's prior yaw interval
with the *same* training hull and record the resulting contour support
displacement (median/tail, raw and normalized pixels). This is sensitivity to
one uncertain angle, not an absolute error bound, statistical confidence
interval, or joint propagation of all training camera errors. The remaining
silhouette residual can include inaccurate masks, camera registration,
source inconsistency or an overly strict occupancy construction; do not
automatically assign it to true nonrigid shape.

Where several independent marker regions really are visible, optionally test
one additional bounded rigid camera correction at a held frame using only the
already reconstructed camera-marker points. Measure different excluded markers
after that fit. This is a diagnostic with observed held pose markers, **not**
the independent angular validation above and never authorization to adopt
per-frame warping. At a near-repeated front pose, direct short-baseline patch
matching (no long flow chain), forward/backward error, photometric patch
agreement and one common rigid adjustment can distinguish large accumulated
tracking drift from a repeat-view inconsistency. It does not prove that all
intermediate generated views share a rigid 3D surface.

Maintain a separate table of genuine missing directions/regions. A single
ear-only rear oblique view lacks independent multi-region pose constraints even
if many cartilage pixels track successfully. Prefer new, same-subject
registered references with a known camera or clearly persistent features at
both rear obliques/rear, or a controlled known-geometry exercise, rather than
fitting the same doubtful clip repeatedly. When new independent observations
are unavailable, freeze the rejection and the current calibration; do not
invent an improved pose or start a new geometry variation on the revealed
held views. Validate the editable role mesh and its fixed-light appearance
separately.

## Reproducibility and validation of implementation

Keep actual marker/mask inputs, image overlays, measured camera parameters and
role-specific results in the authorized role workflow; shared documentation and
generic code must not contain private source pixels, extracted character
landmark coordinates or role calibration values. Save exact source and roster
hashes, split decisions, observations, model bounds, actual camera matrices,
per-marker predictions and error summary, and the independent support test.
If extracting a reusable implementation, verify a role-neutral known rigid
synthetic sequence with explicit known camera perturbations, contradictory
landmarks versus silhouettes, occluded and missing supports, and ill-conditioned
single-region tracks. Known-shape fixtures test numerical recovery; they do not
establish accuracy on a generated unknown-shape reference.

See also [the controlled known-camera counterexample](known-camera-veto-counterexample.md): a feature plus silhouette gate can falsely accept a harmful camera correction; a sensitivity-based abstention is a hypothesis for prospective validation, not a demonstrated fix.
