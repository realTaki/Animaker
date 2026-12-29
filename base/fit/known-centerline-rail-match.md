# Optional measured 3D rail correspondence on a known centerline

When two independently measured ordered 3D rail polylines and their actual
dense centerline guide are already known, match stations by the qualified
local normal-plane intersections rather than assuming independent normalized
arclength positions coincide. This is a pure measured-input operator; it
does not construct a mesh or change a modeling or fitting default.

## Inputs and output

Use original finite Float64 coordinates in the same frame and **metres**.
Supply the known dense centerline `C[N,3]` (at least 24 noncoincident rows),
its strictly increasing measured normalized cumulative arclength `t[N]`, and
two ordered independently normalized-arclength-resampled source rails as
`rails[2,1001,3]`, with measured endpoint anchors and positive segments.
Use `resample_observed_rail` on each original measured rail separately when
the input samples are unevenly spaced. The caller remains responsible for
semantic rail/guide identity, correct order, units and measurement provenance;
numerical shape/finite/arc checks alone do not establish them.

```python
import numpy as np
from base.fit.known_centerline_rail_match import (
    normalized_measured_arc,
    resample_observed_rail,
    match_known_centerline_rails,
)

# C, measured_rail0, measured_rail1 are independently acquired measured XYZ.
t, guide_length_m = normalized_measured_arc(C)
r0, length0_m = resample_observed_rail(measured_rail0)
r1, length1_m = resample_observed_rail(measured_rail1)
result = match_known_centerline_rails(C, t, np.stack([r0, r1]))
paired = result["B"]
# Paired points are usable only where paired["valid"] is True.
# Retain exact observed endpoint anchors separately.
```

For the original interior guide stations 2 through N−3 (two near-terminal
rows at each end excluded), A returns the equal-normalized-arc comparison.
B uses the normalized numerical derivative of the known C at the same
stations and intersects each finite independently observed polyline with
the C-normal plane within the fixed normalized arc bracket t±0.15,
clipped to [0,1]. Exact observed zero samples are included with 1e-10 m
plane tolerance, roots deduplicated at 1e-8 normalized station. A flat
local interval, no root or multiple local roots on either rail gives an
unknown row. Eligible joint root stations must increase on both rails
relative to the original endpoint anchors; order failure abstains for the
entire B chart. Original endpoints remain exact.

Each arm is a dictionary with original `rows`, Boolean `valid`, normalized
rail coordinate pairs `s`, observed interpolated `xyz` (two measured 3D
rail points per row) and exact measured `endpoints`. Unknown B rows retain
False and NaN across both rails; no fabricated correspondence or automatic
fallback. The result separately exposes local and global root counts, local
flat ambiguity and the locally supported mask before the order guard.
Global multiple-root evidence is recorded separately; the original narrow
method selects only within the explicitly supplied local bracket and the
four source-selected actual charts had zero global competing roots. On a
new returning curve, inspect that evidence and preserve unknown branches
where actual identity is uncertain.

Unqualified array type, count, nonfinite, degenerate arc/tangent, invalid
known guide stations or unsupported numerical scale raises ValueError.
The original study's observable discrimination gates (≥2 mm axial arc
mismatch, median chord≥4 mm, ≥80% joint local support and monotonic order)
are reported in `original_observation_qualification`. They describe whether
a new input resembles the tested source scope, not a physical or general fit
gate. Local mathematical support may exist even when this source-evidence
qualification is false. The matching helper does not read hidden pairing
labels, guess C/rails from images, infer thickness/twist or claim mesh quality,
contact, art or continuous physical safety.

## Actual source evidence

[Q3/e45](../../researches/Q3/e45/experiment.ipynb) on four real qualified
Miry/Kimi native charts, the same original dense 3D C and independent 3D
observed rails, and held original native station labels only as evaluator:
**5/5 scoped comparison**. 157/157 matched stations (314 original paired
endpoints), equal-owner endpoint RMS 4.74882→0.221476 mm, chord-width RMS
2.40957→0.015758 mm, chord-angle RMS 19.4766→1.2510 degrees. Method CPU
previously measured 5.37→75.68 ms, a small absolute workload but higher
cost; actual known source inputs, not recovered 3D shape or a full surface.
The separate [fresh exact implementation replay](../../references/native-rail-correspondence/replay.md)
reproduces all eight original complete A and B typed prediction arrays,
157 native labelled rows and original scalar metrics, with no retiming.
Analytic API guards only, not additional synthetic modeling evidence.
