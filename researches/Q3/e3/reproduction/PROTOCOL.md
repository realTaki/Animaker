# Controlled independent-authored layered-ribbon clearance experiment

Protocol locked before fixture optimization or intersection evaluation. No role/reference/game geometry, no repo edits, cloud CPU only.

## Question and criterion

Does replacing a hard station-wise clearance clamp by a fixed coupled curvature-regularized solve improve actual surface/centerline smoothness while preserving intended root contacts and producing no new strict intersections, at the same physical mesh/sample budget? Predicted: hard local projection introduces sharp turns near obstacle shoulders; smooth solve distributes deformation. Station constraints alone may fail actual-between-sample mesh checks. A provably infeasible corridor must reject.

## Fixed authored fixture

- y in [0,1.2], 49 equally spaced rings, 12 vertices per closed elliptical section, two unique terminal cap centers. Identical radius formula, physical ring identities and triangle indices in every method. Tangents from same center samples, orthogonal planar transported width axis, out-of-plane z axis. Body width max .036, thickness max .014, fixed taper. Desired x_i(y)=start_i+.009 sin(2πy/1.2+.35i) sin(πy/1.2)^2, z=0. Starts for two [-.10,.065], three [-.165,0,.165]. First 7 and last 5 rings fixed exactly. Small closed root block spans all strands at y=-.025..+.05, z ±.05; old actual strict root contacts must remain bit-identical, no other contacts permitted.
- Obstacles independently authored closed left/right walls with piecewise-linear x(y), z±.075, y=-.03..1.23. Left extends to x=-.50, right to x=.60. Fixed cases:
  - FIT two-short: left x=[-.25,-.25,-.10,-.10,-.25,-.25], y=[-.03,.43,.46,.58,.61,1.23], right x=.40.
  - FIT three-high: left x=[-.27,-.27,-.015,-.015,-.27,-.27], y=[-.03,.45,.49,.64,.68,1.23], right x=.42.
  - HOLDOUT three-shifted: left x=[-.27,-.27,-.035,-.02,-.02,-.27,-.27], y=[-.03,.56,.61,.67,.73,.78,1.23], right x=.405. Algorithm parameters fixed before all runs; independent new obstacle layout, not source-image holdout/pose.
  - NEGATIVE three-infeasible: left x=[-.27,-.27,.10,.10,-.27,-.27], y=[-.03,.45,.49,.64,.68,1.23], right x=.28. Corridor cannot fit local separation. Reject.
- Obstacle shapes do not physically overlap root block. Actual root contacts are the only allowed strict pair IDs; all other strict intersections must be zero. Actual strict noncoplanar crossing gate and sampled physical wall clearance; no claim coplanar/continuous collision certification.

## Matched arms

A hard-local: independent per-station left-to-right hard clearance projection, x=max(desired, left envelope, previous+separation), reject if right envelope cannot fit; roots/tips fixed. No smoothing. Toy analog, not source-code reproduction.
B hard-feasible: constrained quadratic projection with curvature λ=0; same complete linear constraints as C. Minimizes squared deviation to authored x. Mechanistic control.
C coupled-smooth: same variables/constraints as B, minimize mean((x-X)^2)+.0015 mean(((x[j+1]-2x[j]+x[j-1])/dy^2)^2); analytic gradient, SLSQP ftol1e-11, maxiter180, same initial hard-local. Fixed hyperparameter, no tuning after results.
- All methods use same per-station wall envelope: lower=max actual left x over y±wmax +wmax+.008; upper=right−wmax−.008. All enforce pair separation 2*wmax*(1+.75)+.008=.134. B/C also enforce slope abs(Δx)≤.75dy. A lacks global slope (difference explicit; B isolates weighting). Fixed stations exactly.
- Same physical section generation, no width/height/sample/topology/obstacle changes. If solver fails tolerance/exact gate, record as failure; no line-search tuning after held outcomes.

## Predeclared measurements and decision

Actual station violations/max slope, displacement RMS/max vs authored, centerline max and p95 turn body excluding first7/last5, mean squared physical second derivative, ring widths/thickness/orthogonality, min tri area, finite normal/winding/edge incidence, physical mesh counts, actual exact old root pair IDs, strict new nonroot crossings by obstacle/strand/self, sampled real wall clearance at actual ring and longitudinal edge midpoints, center separation, solve/total gate CPU runtime (single descriptive, no speedup claim).
C passes controlled benchmark only if BOTH fits and HOLDOUT have feasible actual meshes, exact root pairs, zero nonroot strict crossings, good topology/section invariants and real sampled clearance; reduce body max turn ≥25% versus A each and p95 no worse. If A invalid, disclose its invalidity rather than call equally safe. RMS displacement ≤2× A (tradeoff failure otherwise). Compare C vs B separately; no claim general method. Negative must reject all or mark failure. If gates fail stop and retain negative outcome, no production refit. A strict failure does not justify weakening gates.

One local script and fixed cases; record source/protocol hashes before launch. Correct implementation bugs only with disclosed revision and retained failed run, not numerical/visual tuning after held. No shared writes.
