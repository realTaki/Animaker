# Explicit crease profile coefficients

A transparent optional continuous profile for known crease locations. This is a small function-family helper alongside the existing curve and surface math, not a mesh generator or an automatic image parser. Use when an observed fold genuinely changes the gradient at a crease and retaining a smooth global derivative is undesirable.

`truncatedPowerBasis(t, {degree, hinges})` returns the polynomial basis (1,t,ldots,t^d) and each positive-part term ((t-k)_+^p) at a declared interior knot. Power 1 allows a continuous slope break (C0); higher powers successively retain derivatives. Knots must be strictly ascending, distinct and interior. Signed coefficients are **basis weights**, not points interpolated by the profile.

`tensorHingePoint(control,u,v,spec)` uses the same v-row/u-column convention as `tensorSpline`: each v coefficient row is a Bezier curve in u; the cross-section combines those evaluated signed coefficients with the explicit profile basis. Evaluate in consistent units and choose knots using actual observed physical creases. The existing spline can represent larger piecewise polynomial spaces with appropriate repeated knots; this helper exposes the exact sparse global polynomial plus declared hinge form used in the local studies.

Evidence:
- [Q9/e20](../../researches/Q9/e20/experiment.ipynb), actual native local hem: at equal representation capacity and shared visible material-grid labels, explicit profile avoids the smooth fit's 14 strict crossings and reduces unobserved node and crease-turn errors; the locked overall both-valid comparison rejects. Aggregate held contour and source-surface RMS differ little.
- [Q9/e21](../../researches/Q9/e21/experiment.ipynb), a different actual native wrapped strap: lower unseen-node and boundary-coordinate error, but held silhouette and native-context seam intersections worsen, and the locked comparison rejects. Same crease-turn metric is not informative there because adjacent material rows were already observed. This is not universal evidence for explicit creases.

After independently reproducing the two experiments, use the local replay QA to verify the unit math and actual 77/152 candidate point evaluations (no new fitting or model call):

    python tools/qa/prepare-crease-profile-replay.py --e20-run /path/to/e20-replay/run --e21-run /path/to/e21-replay/run --out /path/to/local-only-packet.json
    node tools/qa/check-crease-profile.mjs /path/to/local-only-packet.json

The actual fitted coefficients and geometry remain local; the source-safe receipt records their digests and numerical error. A standalone unit check is also available without an argument. Evaluate actual export winding, indices, intersections, seams and bound geometry after any edit; the coefficient function alone does not enforce those physical properties. This is an optional utility, not a role default or new runtime dependency.
