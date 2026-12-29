# Editable brush envelopes and sections

A tapered brush, hair strip, pointed ornament or broad leaf is an editable **spine + cross-section + longitudinal profile**. Shape and guide are separate controls. Use real observed rails, position, width and depth to choose a form. These functions are small optional source formulas in [brush-math.mjs](brush-math.mjs), building on [curve/surface mathematics](shape-math.md); modify the formulas freely. They return coordinates, not a model, mesh connectivity, material, rig, UVs or automatic clearance.

![Analytic shape controls and actual CC0 native-observation replay / local edit](../../references/brush-math-native.png)

### Longitudinal profile

Let `s∈[0,1]` increase from root to tip. Let `r,m,p` be physical root, maximum and tip half-extents, with maximum at `a`. A two-sided half-sine is an intuitive starting envelope:

```text
s ≤ a: r + (m−r) sin(πs/(2a))^q_r
s > a: p + (m−p) sin(π(1−s)/(2(1−a)))^q_f
```

At a maximum at root/tip use only the nonzero-length portion, with the endpoint equal to the maximum. The helper accepts exactly those endpoints: true zeros remain zeros. The positive powers change the rise/fall shape; powers below one can give steep endpoint derivative, so inspect the guide and transitions.

```js
import {sineTaper, brushProfileAt} from './base/model/brush-math.mjs';
const pointed = s => sineTaper(s, {root:0, peak:.024, peakAt:.38, tip:0});
const broad = s => sineTaper(s, {root:.024, peak:.024, peakAt:0, tip:0});
// Physical half-extents in metres. Independently choose section depth.
const depth = s => sineTaper(s, {root:0, peak:.004, peakAt:.60, tip:0});
const controls = [[0,0,0,0], [.38,.024,.003,.18], [.72,.014,.004,.35], [1,0,0,.5]];
const {halfWidth,halfDepth,roll} = brushProfileAt(controls,.60);
```

The rows `[s, halfWidth, halfDepth, rollRadians]` use simple linear interpolation and independent values. Roll is intentionally **unwrapped** (e.g. 170°→190° when crossing a half-turn). Add observed stations if a sparse profile misses width or a deliberate sharper shape; the observed centerline alone does not specify depth. Historical Q3/e21 C compressed a dense measured width profile to six descriptors and missed its held width/contour tolerance.

### Cross-section construction

Use dimensionless section coordinates `x∈[-1,1]` and depth, then multiply by independent physical half-width and half-depth. The smooth ridge function uses side-relative distance `d` from a selected peak, `(1−d²)^q`. Power .5 gives ellipse-like arch, 1 parabolic, larger powers a narrower peak; crest position, front/back profiles and depth are independent.

```js
import {smoothBrushSection, facetedBrushSection, brushDepths} from './base/model/brush-math.mjs';
const lens = smoothBrushSection(); // [-1,1] support in both axes, symmetric
const ridge = smoothBrushSection({edge:-1, back:-1, crest:1,
                                  ridgeX:.25, frontPower:1.1,
                                  frontSteps:12, backSteps:4});
const angular = facetedBrushSection(); // historical e21 B fixed 8-point shape
const angularEdit = facetedBrushSection({ridgeX:.15, shoulderFraction:.6});
const depthAtX = brushDepths(.25,{edge:-1,back:-1,crest:1,ridgeX:.25});
```

- Set `edge=0, crest=1, back=-1` for a lens with positive and negative arches. Set `edge=back=-1, crest=1` for a flat backside and a crest displaced relative to the support-box center. Set `ridgeX` independently from `backRidgeX` to control asymmetry. Positive depth faces the authored section normal.
- The default explicit faceted polygon travels from positive edge along the high face and back to the start: `[(1,−1),(.6,.5),(0,1),(−.6,.5),(−1,−1),(−.6,−1),(0,−1),(.6,−1)]`. Edit the three front positions independently from the back. The ridge can move with exact edge support only when it preserves the section's extrema.
- A smooth sampled outline includes the authored crest and edge samples; even front/back segment counts split exactly through the respective ridge, and endpoints are shared once. Smooth and faceted have different shape and sampling contracts: select according to actual observed curvatures/creases, not an assumption that one is universally correct.
- Actual physical depth span is `(crest−back) * halfDepth` (normally `2*halfDepth` when -1/+1). Scaling a profile is not equivalent to estimating true section orientation or real geometry from a silhouette. The reference `center` need not be a centroid for an asymmetric shape.

### Frame and point generation

Choose an actual local width axis at the root, then transport it along the guide. The same root axis and tangent produce the same frame; an optional normal-based frame uses the local outward normal projected into the actual section plane. In either case control independent roll explicitly.

```js
import {bezier,bezierDerivative,sampleArcLength,transportFrames} from './base/model/curve-math.mjs';
import {brushRing,brushProfileAt,facetedBrushSection,frameFromSectionNormal} from './base/model/brush-math.mjs';

// Example authored controls only (not a captured character part).
const P=[[0,0,0],[.015,.04,.016],[.028,.10,.025],[.04,.15,0]];
const {t,points}=sampleArcLength(s=>bezier(P,s),17);
const profile=[[0,0,0,0],[.4,.022,.004,.20],[.8,.010,.002,.38],[1,0,0,.50]];
const params=t.map(s=>brushProfileAt(profile,s));
const frames=transportFrames(t.map(s=>bezierDerivative(P,s)),[1,0,0],
                              {roll:params.map(p=>p.roll)});
const section=facetedBrushSection({ridgeX:.18});
const rings=points.map((c,i)=>brushRing(c,frames[i],section,params[i].halfWidth,params[i].halfDepth));
// First and last rings are each one true apex vertex. Interior rings have 8.
// Or use an explicit normal at one station:
// frameFromSectionNormal([0,1,0],[0,0,1],.2)
```

A true endpoint zero in both half-extents returns one coordinate, not many coincident vertices. The consumer connects an endpoint apex to the adjacent ring, uses consistently ordered side triangles, and caps a broad open root deliberately when needed. A zero width with positive depth is a collapsed 3D section, so choose a sheet/rail representation instead. Preserve positive width/depth inside a connected solid, correct winding, UV seam and consistent index map; actual Float32 rounding, folds, self/crossing and skin/animation need separate inspection. Abrupt reversals or near-parallel section normal hints are ill-defined: select a meaningful frame or change the guide. Generic point evaluation does not automatically orient section order to a changing path, invent thickness floors, or create topology.

For compatible existing authored guide work, the current [taperedLockData](../neutral-study/tapered-lock.md) takes `[s,halfWidth,totalThickness]` and builds a rooted closed crescent or ellipse with a true tip. Convert independent width/depth samples to that API's specific total-thickness convention, checking its thin-section constraints. It does not accept the arbitrary new polygon/roll profile: use the small formulas as editable references and retain your own mesh operator for custom sections. The [legacy strand](../neutral-study/legacy-strand.md) supports a true zero-width endpoint but its thickness relation is fixed; the bare point evaluator here keeps width and depth independent. Use actual section geometry, not a new universal mesher or role default.

### Actual qualification, not a new modeling result

```sh
node tools/qa/check-brush-math.mjs
# Optional historical actual external evidence: this private study directory
# includes the original observations/frozen receipts and actual B candidates.
python tools/qa/check-brush-e21.py --repo . --study /path/to/original-e21-study --out /tmp/brush-replay
```

62 counted analytic checks cover pointed/broad-root envelopes, endpoints, independent width/depth/unwrapped roll, smooth and explicitly faceted section supports, ridge edits, projected section-normal frame, roll, degeneracy and single endpoint vertex. This establishes formula behavior, not fit quality.

Actual [Q3/e21](../../researches/Q3/e21/experiment.ipynb) original CC0 Akane front edge1/4/5 B candidates: source-observation-only replay of the existing fixed signed horizontal section prior (not a true moving section-normal/RMF). All three reconstituted arrays exactly match frozen Float32 P, indices and actual GLB triangle-corner positions (130V/256T each, closed Euler2, isolated strict self0). Existing historical held mean IoUs improved A→B, but true-direction p95 worsened in all three and retained-groom contact was 303/302/314 strict pairs. Full historical gates fail. That is why this implementation remains an optional shape family, not a scientifically approved modeling or collision solution. The old e21 widths used an explicit 0.25mm observation floor and two center caps; that legacy replay behavior is separate from true zero endpoints in the new general functions.

A local ridge-only edit on the actual frozen edge1 B, station 8, moved exactly three front vertices (3.080 mm maximum). All other 127 physical vertices, caps, physical indices and all station extrema are exact; isolated geometry remains closed, no degenerate faces and strict self0. This is one deliberately specified parameter edit, **not** an improved source fit, native skin edit, new held assessment or resolution of prior retained-groom intersections. The externally acquired actual study inputs are required for replay. See [the exact scalar receipt](../../references/brush-math-native-result.json). No private source assets, candidate GLBs, source arrays or derived raw positions are bundled.
