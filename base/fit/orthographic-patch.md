# Orthographic thin-patch inverse fit

The optional `base.fit.orthographic_patch` helper fits a **single identified
thin, forward-facing open surface** from calibrated horizontal orthographic
yaw observations. It creates new polygon topology from the front mask, with
optional shared-edge subdivision, then solves a 3-parameter affine plane
or 6-parameter quadratic depth. This does not estimate cameras, infer
semantic instance masks, reconstruct hidden volumes, or fit arbitrary
curved, self-occluded geometry. Do not use it to replace a whole eye socket,
eyeball, head, or generic hair solid.

Requires NumPy, SciPy and the pinned OpenCV headless package in [QA requirements](../qa/requirements.txt).
Coordinates must share a single origin, pixel scale, pose and dimensions.
Axes in this helper are X right, Y down, Z forward. For horizontal yaw
`theta`, image u is `origin_x + X*cos(theta) - Z*sin(theta)`, v is
`origin_y + Y`. Convert pixels to world units using the independently
calibrated scale, and explicitly convert Y convention at export. The
front mask must be exactly one hole-free, unclipped, four-connected Boolean
component. Any observation touching an image border is rejected: the crop
would create artificial boundary observations. Provide each **identity-resolved** component independently.

```python
from base.fit.orthographic_patch import boundary_mesh, feature, fit_depth

# front_bool and observed_by_yaw are already registered 2D inputs.
# initial_z_px is a stated prior, not a source depth observation.
xy, faces, topology_receipt = boundary_mesh(front_bool, subdivide=False)
coeff, fit_receipt, center, radii = fit_depth(
    front_bool, observed_by_yaw, [-45., 45., -60., 60.],
    "plane", initial_z_px,
)
if coeff is None:
    raise RuntimeError(fit_receipt["rejected"])
z = initial_z_px + feature(xy, center, radii, "plane") @ coeff
# np.column_stack((xy, z)) and faces are your new independent open mesh.
```

The solver pairs ordered row intervals at the same registered image y and
uses only equal run counts. Missing, very grazing or split rows are not
zero constraints. Repeated estimates of the same front boundary point
share total confidence <=1. It reports actual rank, conditioning, matched
row counts, fit error and invalid monotone-projection rows, and rejects
underdetermined/invalid observation geometries rather than inventing
depth. The fixed quadratic alternative has more freedom, not automatically
greater fidelity. Use the coarse polygon for an identified plane; subdivision
can serve curved alternatives. A thin patch is intentionally open and is
not certified as an assembly, manifold volume, or animated surface.

Run the role-free tests in `base/qa/test_orthographic_patch.py`. They use
synthetic concave masks with known plane/quadratic projection, new held yaw,
area/topology checks, missing observations and malformed inputs. For actual
characters, freeze parameters before evaluating separate camera holdouts;
render the original low mesh/wire and actual candidate, inspect visibility,
depth when independently known, and collision/attachment as separate gates.
A close mask alone is not likeness. Whole head and style still require the
existing visual gate. If normal masks are physically occluded, use actual
separate-layer visibility observations where authorized, or report unknown.

## Thin curved ribbon alternative (opt-in)

A known independent thin line/ribbon can rasterize into several disconnected
several-pixel fragments. Do **not** close holes or fill missing observations
to disguise occlusion. If the semantic identity is explicitly supplied as
one continuous component, the following candidate is an inspectable
continuity hypothesis, not a claim derived from raster fragmentation.

```python
from base.fit.orthographic_patch import ribbon_mesh, fit_ribbon_depth, feature

xy, faces, center, radii, profile = ribbon_mesh(
    front_bool, stations=17, assume_continuous_component=True,
)
coeff, receipt, center, radii = fit_ribbon_depth(
    front_bool, observed_by_yaw, [-45., 45., -90., 90.],
    "ribbon-cubic", initial_z_px, assume_continuous_component=True,
)
if coeff is None:
    raise RuntimeError(receipt["rejected"])
z = initial_z_px + feature(xy, center, radii, "ribbon-cubic") @ coeff
```

The ribbon estimates a cubic front centerline and positive width using
actually visible pixel columns. Raw masks are not altered. Any fragmented
front requires an explicit continuity opt-in; >2-pixel interior missing span,
<90% visible columns, multiple disjoint vertical runs in a column, or a
clipped/empty input is rejected. The candidate may predict geometry in a
small unknown span; report `unknownColumnIndices` and evaluate false
positives instead of silently treating it as observed. This is not a
general broken-contour completion tool. Depth fits actual unfilled mask rows
with equal ordered run counts and at most two runs. The plane (3) is the
matched geometry baseline; the ribbon-cubic (5) adds cubic depth versus
X plus linear Y slope. Both use the same robust solver above. No claim of
independent along-curve parameter identity when the projection turns back,
or of visible thickness at truly hidden sections. The shape is a single
open graded strip; striped optical ink, contact to another host, minimum
clearance, off-plane rotations and expressions all need independent tests.

`base/qa/test_orthographic_ribbon.py` checks a genuinely rendered synthetic
nonplanar strip against a held yaw, planes versus curve, explicit gap
hypothesis, invalid gaps/bands/station counts. Use enough stations for the
observed curvature and quality; the default is not a global triangle cap.

For related controlled experiments on missing interior depth, rear visibility,
and feature identity, see [surface observability](orthographic-observability.md).
