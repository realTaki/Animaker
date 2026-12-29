# Editable curve and surface reference mathematics

These are small, dependency-free, **optional** source functions. Copy, adapt or combine them with a role's measured shape. They are not a mandatory DSL, generator, topology solver or fitted character library. They work on arrays, so the same formulas can be translated directly to Python/Blender, or passed into Three.js. Standard Animake geometry uses metres, +Y up and +Z front; mathematical functions are unit-independent, with angles in radians. Keep the original source/camera and unit transform alongside any fitted controls.

## Curves: select the representation before tessellating

| Function in [curve-math.mjs](curve-math.mjs) | Controls and useful meaning |
|---|---|
| `bezier(P,t)`, `bezierDerivative(P,t)` | Explicit endpoint and tangent handles. For a cubic, `P0/P3` are endpoints and derivatives are `3(P1−P0)` and `3(P3−P2)`. Good for the precise sweep of a leaf, lid, brow or border. Join neighbouring pieces using aligned handles and the appropriate derivative magnitude if C1 is intended. |
| `clampedKnots(n,p)`, `splineBasis(n,p,t,knots)`, `bspline(P,t,{degree,knots,weights})` | Local cubic motion; knots allocate support. The curve is a weighted sum of controls, not an interpolator of every internal handle. Positive rational weights allow exact conic arcs, e.g. quadratic quarter circle `[[1,0],[1,1],[0,1]]`, weights `[1,sqrt(.5),1]`. Non-clamped knot vectors use their natural parameter domain. Knot repetition lowers continuity; a complete interior break is allowed. |
| `helicalArc(t,{origin,axis,radial,angle,rise,scale})` | Measured 3D axis, perpendicular initial radial vector, beginning/end phase, axial advance and optional linear taper. Set `rise=0` for an arc. Not a fitted 3D hair helix, braid, or variable-phase reconstruction method. |
| `sampleArcLength(at,count,{dense})` | Dense-polyline approximation to equal travelled distance. Returns original t, evaluated points, estimated length. Check convergence at a finer density when a sharp turn matters. |
| `transportFrames(tangents,rootWidth,{roll})` | Use the artist's transverse root axis projected into the tangent plane. Discrete shortest rotation between tangents; optional explicit absolute station roll. Right-handed `width × depth = tangent`. A tangent reversal is ambiguous, so replace it with a well-defined guide. This is the elementary rotation approximation, not the higher-order double-reflection algorithm or a clearance guarantee. |

For a spline least-squares fit, construct one row of `splineBasis` for each **observed** sample `t_i`, and solve `min ||W^(1/2)(B P - X)||² + λ||D²P||²` with a standard QR/SVD least-squares solver. Keep exact endpoint controls fixed if required, and report rank/conditioning. Reliable semantic sample identity or an ordered chart matters more than curve order. If only images are known, replace X with calibrated projected constraints and mark obscured samples unknown, rather than inventing 3D coordinates. With a nonuniform native station sequence, index and physical arc length are different parameters.

## Surfaces: separate the evaluated field from mesh realization

| Function in [surface-math.mjs](surface-math.mjs) | Intended use |
|---|---|
| `ruledPoint(a,b,u,v)` | Linear blend between two consistently parameterized rail curves: `(1−v)a(u)+v b(u)`. Edit either rail and the intervening points follow. A useful starting surface, not a guarantee of correct bulge or fabric. |
| `coonsPatch({bottom,top,left,right})` | Sum two ruled blends minus bilinear corner overlap. All four observed borders participate; exact matching corners give exact C0 borders. To join arbitrary patches smoothly, additionally match actual derivative directions across boundaries and check interior Jacobians/folds. An explicit nonzero corner tolerance is approximate. |
| `tensorSpline(P,u,v,{degreeU,degreeV,knotsU,knotsV,weights})` | Tensor grid (v rows, u columns) of polynomial or rational basis functions; control the interior independently. Useful for a broad unbranched patch with editable rows/columns. Irregular topology, sharp creases and true openings may need multiple patches or a semantic cage instead. |
| `sweepPoint(center,frame,section,halfExtents)` | Evaluates `C + w x e_width + h y e_depth` for an arbitrary local section `(x,y)`. A lens, crescent or ellipse is a choice of section, not a different renderer. Fixed section points can be varied per station; a zero-width endpoint is realized with a **single** mesh apex, not a collapsed ring. |

### Small example: editable swept leaf coordinates

```js
import {bezier, bezierDerivative, sampleArcLength, transportFrames} from './base/model/curve-math.mjs';
import {sweepPoint} from './base/model/surface-math.mjs';

// Demonstration controls, NOT a measured character lock. Replace with your guide.
const P = [[0,0,0], [.03,.06,.02], [.02,.10,.04], [.04,.15,0]];
const {t, points} = sampleArcLength(s => bezier(P,s), 13);
const frames = transportFrames(t.map(s => bezierDerivative(P,s)), [1,0,0]);
const side = points.map((c,i) => {
  const s=t[i], halfWidth=.014*(1-s), halfDepth=.004*(1-s);
  return sweepPoint(c, frames[i], [1,0], [halfWidth,halfDepth]);
});
// Use the two rails or a station section to build real indexed geometry.
// A single unique cap/tip, seam UV duplication, surface normals, joints and
// physical crossings are mesh/export concerns, not solved by curve evaluation.
```

For directly tested mesh construction prefer the existing editable [swept ribbon and tapered locks](../neutral-study/tapered-lock.md), [explicit surfaces](../neutral-study/indexed-surface.mjs), [form.ts](form.ts), [cloth edge sheets](../garments/edge-sheet.mjs), or [cage subdivision](../neutral-study/subdivide-quad.mjs). The current functions complement these, without changing their APIs or outputs. A thin sheet with explicit side/outer loops, a connected closed body, or a point apex needs a different meshing contract. Verify the actual Float32 export for degenerate/nonmanifold triangles, correct winding, UV/normal seams, contact/collision, and deformation. Choose smoothness where the actual shape is smooth; preserve intentional crease, sharp hair tip, mouth opening and material edge.

## Verification in this release

```sh
node tools/qa/check-shape-math.mjs
# Optional exact external CC0 native fixture, not bundled:
python tools/qa/check-shape-math-native.py --repo . --girl-vrm /path/GirlA_kemomimi.vrm --out /tmp/native-shape-math
```

151 deterministic analytic assertions cover endpoints, basis partition, rational circle, repeated knots, knot domain, arclength/zero length, frames/roll and degeneracy, ruled/Coons boundaries, tensor patch and section validity. Independent SciPy basis cross-check and native geometric check use the existing NumPy/SciPy/Matplotlib QA environment; no model or new runtime dependency. The native check holds out real alternating vertices/ring stations and real chart interior; its source topology is known. See [actual receipt/plot and paper-supported shape atlas](../../references/shape-math-atlas.md). A native UV/chart edge is not necessarily an artist-authored hair lock. A numerically accurate evaluation of a spline does not mean the selected low-dimensional representation fits that shape.

For actual crease locations, the [optional continuous truncated-power profile](crease-profile.md) exposes an explicit C0 slope break and signed tensor basis coefficients without imposing a universal smooth family. [Actual native coefficient parity](../../references/crease-profile-native/README.md) connects it to the matched hem/strap studies; shape, source-relative seam and physical validation remain separate.
