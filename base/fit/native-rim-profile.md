# Native-rim radial Hermite profile: connect actual measured boundaries

Use this optional NumPy reference when two existing ordered, open, unbranched native rims have to be connected, e.g. a neck to shoulder carrier or a sleeve/body interface that is truly a smooth shared surface. The input is measured native rim geometry, not a silhouette-only estimate. Edit the functions or controls directly. No mandatory new role pipeline or neural model.

## Choose the chart before the formula

Use a local right-handed frame, X width, Y increasing along the attachment axis, Z depth. Supply **two ordered physical polygon cycles**, unique vertices (no repeated UV closing vertex), outward physical geometric normals from the retained adjacent host triangles, and one common XZ origin. The two cycles can have different native counts and nonplanar Y. Rotate each cycle to its smallest polar phase only; maintain its semantic order. A reversed/branched/non-star-shaped rim, missing directional observations or poor outward radial tangent support needs another chart or topology, not automatic point sorting.

The normalized phase runs from 0 to 1 (exclusive), θ=2πu−π, radial direction d=(sin θ, cos θ). A ray intersects the actual piecewise-linear polygon edge; only then interpolate its native Y and geometric normal. For a qualified face normal n, the slope of the meridian radius with respect to Y is:

    dr/dY = −nY / dot(nXZ, d)

The denominator must be positively separated from zero. For each phase, two actual radii r₀, r₁, actual axial span h=Y₁−Y₀>0, and slopes m₀,m₁ define:

    r(t) = (2t³−3t²+1)r₀ + (t³−2t²+t)h m₀
           + (−2t³+3t²)r₁ + (t³−t²)h m₁
    Y(t)=Y₀+t h;  XZ(t)=O+r(t)d

This is cubic Hermite in sampled radial meridians, equivalent to cubic Bézier handles r₀, r₀+h m₀/3, r₁−h m₁/3, r₁. It preserves measured asymmetric shapes and varying center, width and depth instead of requiring two ellipses. Section widths/depths and bounding-box center are *derived* from the actual profile's projected contour. These are not independent fitted target measurements. The profile has analytic meridian derivatives, and each queried meridian's interior radius extrema are checked. Native polygon corners can produce angular derivative discontinuities; full surface smoothness or source accuracy must be checked separately.

## Small callable interface

    from native_rim_profile import (
        PolarRing, RadialHermiteProfile, adaptive_ring_plan,
        realize_profile, interpolate_ring_values, section_metrics,
        meridian_diagnostics, profile_mesh_rays,
    )

    # Actual native ordered boundary arrays; no illustrative model assumed here.
    low = PolarRing(lower_positions, lower_geometric_normals, origin_xz)
    high = PolarRing(upper_positions, upper_geometric_normals, origin_xz)
    profile = RadialHermiteProfile(
        low, high,
        min_radius=.015, min_radial_normal_dot=.45,
        max_abs_radial_slope=.95,
    )  # example metre bounds from the verified Manju role, not universal
    points, dpoints_dt = profile.evaluate(profile.support, [0., .5, 1.], True)
    metrics = section_metrics(profile, profile.support, [0., .5, 1.])

    plan = adaptive_ring_plan(
        profile, max_arc=.003, max_chord_error=.00015,
        max_turn_deg=12, min_axial_gap=.00035,
    )  # explicit role tolerances, use actual dimensions and intended curvature
    P, F, ring_offsets = realize_profile(profile, plan, dtype="float32")

The finite support comprises union of both endpoint-native phases and each angular interval midpoint. Longitudinal adaptive sampling checks own profile arc estimate, chord residual and cumulative tangent turn on nine samples per interval by default, splits only when warranted, and stops when spacing/budget cannot qualify. Angular sampling starts from neighboring native phase roster, adds actual support stations where chord residual exceeds declared tolerance; both end rosters remain exactly native, no new seam sample off the host. The phase-monotone zipper connects unequal rings by ordered events with deterministic diagonal choice; it does not nearest-match two arbitrary loops. It returns an open bridge (no caps), actual endpoint P rows copied, not averaged. Use the explicit output dtype and verify true native host halfedges/pose continuity. Finer density alone cannot fix a highly curved or intrinsically wrong profile. For the actual Manju neck, expanding the legitimate native attachment domain reduced intrinsic meridian turn p95 132.01°→57.19° and tightest curvature radius 2.00→11.88mm; later adaptive rows represent that genuinely improved mathematical surface instead of hiding a tight fold. Keep this a measured local engineering precedent, not a rule to enlarge every collar.

For shared weights, use the existing [rest owner helper](../model/rest-weight-owner.md) or an explicitly corresponding host row table. Continuous fields may be sampled with:

    effective_weights = interpolate_ring_values(
        profile, plan, lower_dense_weights, upper_dense_weights)
    # Meaningful interior owner policy is the caller's choice.
    # Copy raw original corresponding JOINTS_0 and WEIGHTS_0 on both ends,
    # independent of any top-N interior packing.

The numeric value inputs follow the original ring input order, while PolarRing.order gives the cyclic output permutation. Both endpoint values copied exactly; interpolate dense effective weights (or explicit colors/other continuous values), never categorical joint IDs. The native replay demonstrates the original role's own stable top-four policy and exact P/I/J/W without exposing source assets. Retain exact original joint binding and transforms; real posed seam validation remains necessary.

Use meridian_diagnostics for intrinsic one-directional curvature and sampled cumulative tangent turn. Use profile_mesh_rays on the *actual* exported P/I in the same chart/units; single/missing/multiple positive radial groups are reported separately, errors only on single hits. Supply explicit merge_distance in model units and det_epsilon in units squared, and sufficient sampling. The latter is representation error relative to your own intended profile, not error to an unseen target or proof of no crossings. Existing [patch seam audit](../qa/patch-seam-audit.md) independently measures geometric seams and adjacent strip dihedral, while actual native triangle, skinning/pose and ordinary rendered checks validate the result.

## Scope and actual evidence

These operations supplement [existing curve/surface functions](../model/shape-math.md), [section observations](section_rows.py), [head/neck fitting](head_neck.py), and [semantic boundary zipper](face_openings.py). They do not replace those broader fitting/mesh tools, change defaults, determine source camera or solve branching/hair clearance. The profile requires a qualified common radial chart; a pointed apex, independent cloth layering, branching shoulder or varying independent local axes may need other geometry.

See [actual Manju and separate Willow native evidence](../../references/native-rim-profile/README.md). The Manju connector replays original 765V/1,442T native P/I/J/W exactly, independently qualified native physical seam p95 9.839°/3.583°, all 13,904 intended-profile radial queries single hit at p95 error 0.07663mm. This is replay of an earlier local physically validated role connector, not a new global pose or art pass. Independent existing Willow native leg middle-ring diagnostic (no fit or new candidate) measures mean/p95 radial difference 0.239/.435mm between profile and actual original middle ring. Actual width/depth/center compare against that real existing native design mesh, not an unknown anatomical truth. Analytic unit fixtures test API behavior only.
