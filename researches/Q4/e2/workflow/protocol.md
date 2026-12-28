# Q4/e2 — Actual Pilot upper liner and rooted lash motion

Locked before the first candidate construction/evaluation, using Pilot R212
(`debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede`, actual
exported GLB), its authored three true blink morphs, exact f240 RGB
(`b044da81af95d0a1c6804500cab9b00b16c0456581e88774360816358907a749`),
and one genuine AI expression sheet
(`605dab887b5e35854bf3aee477b8554b2657e80d96126998b021dd9f6cf5ec35`).
The sheet is a design observation, not calibrated multiview or source 3D.
The real baseline already compresses the upper lash onto the closed tarsal
seam; do not replace it with a deliberately poor linear control.

**Arms.** A is the exact original upper-lash rest and original three physical
blink poses, with one shared indexed mesh subdivided only at the same two
domain cuts used by B. Between keys it is the original piecewise-linear
glTF morph. B shares that identical rest surface, liner, triangle budget and
all other original parts. Cut two actual temporal protrusions (upper wing
and outer down-tip), using the existing lid row0 and fixed normalized
thresholds in the driver. Piecewise linear triangle clipping retains the
parent barycentric coordinates; shared cross-cut vertices are precisely
matched at every state. Keep the liner at the original A pose. Each free
clump vertex is carried by the nearest point of its own rest attachment
polyline, with tangent/up/forward local frame rebuilt from the moving
seam. Bend the upper protrusion toward forward and down by 150 degrees
at full close; down-tip 35 degrees. Retain 52% of transverse clump length
at close using smoothstep. These choices precede results. Smile uses the
same closed liner and upward bend observed in the new sheet (a single
sinusoidal rise fit to the closed versus smiling ink centerline, endpoint
chord removed). Both arms get exactly the same smile lid/liner motion:
upper and lower panels taper from their real closing rows to the original
outer rows, shift Y, and preserve depth offset relative to the existing
front optic surface by differential actual XY sampling. Lower lashes and
waterlines share that motion. B rotates upper/down clumps by 12/20 degrees
and retains 75% of side length at smile. No alpha, hidden-side fill or
view-specific geometry; stock glTF clip moves real positions.

**Finite pose validation.** Blink q=0..1 in 18 equal increments; smile
s=0..1 in 6 equal increments after closed. Motion is linearly interpolated
between the three real original blink keys plus one constructed smile key.
Both-eye physical geometry in the actual eye-local coordinate system,
original parent transform unchanged (uniform 1.12 scale). Measure weldable
root seam max gap, actual local strict upper-lash self and intersections
against the two moving lids, fixed optic and all lower lash/waterline
pieces; exclude neither differing strict pairs nor old baseline pairs from
raw reports. Coincident seams excluded from strict test by shared index,
not by globally suppressing contact. Degenerate triangles (area<1e-12 m²)
and minimum local triangle area ratio relative to open; near-collapsed
triangles count if area ratio <.10. Strict crossings exclude tangency and
coplanar overlap, discrete samples not swept contact. Report area-ratio
p10 and count across non-open blink samples; smile metrics separate.
Acceptance: exact neutral shared surface and zero seam gap <=.001 mm
(local) through all poses; B has ≥25% lower average count of near-collapse
triangles on blink than A (common triangles, clump subdomain), and no
additional *total* strict intersections or degenerate triangles in any
sample. Each subdomain must have actual nonempty triangles in both eyes.
Compare actual full-face and eye close-up stock render at yaw 0/+45/-45
open, q=.5, q=1, s=1, with common camera, geometry and lighting.
No excessive visible dangling spike/occluded iris at full closed or smile;
qualitative comparison must prefer B's source-like coherent shapes, not a
numeric-only pass. Generated source open/closed/smile image only judges
visual plausibility of front state, not held geometry error. If any gate
fails, preserve the result and reject this specific representation; do not
retune against it. Exact full source GLB stays private to the authorized
project; publish source/config, aggregate receipts, ordinary screenshots
and one executed reader notebook.
