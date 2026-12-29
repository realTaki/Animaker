# Q9/e3 — Two edge lines on two actual wide garment panels

**Result: the tested wide-wrap use of two-border sheet construction fails
the real garment geometry, source contour and physical pose gates.** This
is a real Animake comparison motivated by the garment workflow review, not
a direct benchmark of EL4CTEO Blender's garment.py or its Surface Deform
operator (the latter is a separate proposed comparison). It tests the
portable Animake edgeSheet implementation, with no added paid service and
no third-party mesh. Both original native authored garments remain the
comparison, not an art or collision-free release.

![Actual original reference, native, two borders, and two borders + folds](results/actual-static-comparison.jpg)

## Actual inputs and fixed paired intervention

- Pilot actual ordinary R212-equivalent GLB (debe36af…), existing positive-X
  half of Coat node192. Its actual first grid/closed rim readback maps 50×46
  cells to 5,186 raw attribute vertices / 9,584 indexed triangles. Native
  shell thickness 3.6 mm.
- Willow actual ordinary baseline GLB (3a81d995…, exact source and migrated
  export in role migration receipt), independently visible negative-X Open
  mantle panel r node285. Actual 35×32 grid, 2,652 raw vertices / 4,748
  indexed triangles. Native shell thickness 1.8 mm.
- Actual two user role body-reference sheets, source nominal front/profile/
  back, not calibrated 3D truth. One original profile source stripe was
  ambiguous at Pilot y300 before looking at any candidate; 47 fixed readable
  source edge observations remain (all model rows present). A shared
  front figure-height scale and per-view ankle/sole translation only align
  the drawings; source cameras/proportions/poses are uncertain.

A is the original actual authored panel. B uses the exact existing
edgeSheet with true original two inner rails, no folds/bulge. C uses
the same actual rails and original generic 3 folds / 15mm depth. Identical
grid count, original material, UV/color, original skeleton and weight
slots, original indices, thickness source values; only selected panel
positions and recomputed geometric normals change. No trim or opposite
panel is reformulated to hide poor joins. Capsule avoidance is the fixed
existing algorithm, with conservative 98th-percentile radii from actual
original bind-joint segments and underlayers. This proxy is affected by
real clothing and boot/hand endpoint dimensions, not a true body SDF.

| Actual outer-tail source-boundary MAE, px | Pilot front | Pilot held side+back | Willow front | Willow held side+back |
|---|---:|---:|---:|---:|
| A native | 12.5 | 6.80 | 4.63 | 16.25 |
| B two borders | 33.5 | 10.87 | 18.50 | 27.06 |
| C two borders + folds | 33.5 | 10.93 | 18.50 | 26.94 |

The predeclared held tolerance over A is 2.455 px Pilot / 3.365 px
Willow. Both alternatives fail for both roles. Pilot side alone improves
slightly while its front and rear lose the intended wrap; no all-view
benefit. Real visible silhouette of selected panel comes from ordinary
GLTFLoader semantic render and common source registration, not fabricated
mask or whole garment union. The original native silhouette is already
imperfect relative to source.

![Actual source and rendered panel edge overlays](results/actual-contour-board.jpg)

## Actual closed-solid and physical motion readback

| Actual bind-local strict self-crossing triangle pairs | Pilot | Willow |
|---|---:|---:|
| A original | 20 | 0 |
| B mapped/readback | 4,975 | 2,309 |
| C mapped/readback | 5,501 | 2,325 |
| B direct native edgeSheet quads triangulated | 4,942 | 2,374 |
| C direct native edgeSheet quads triangulated | 5,448 | 2,449 |

All closed shell Euler 2, no boundary/nonmanifold and no new degenerate
triangles at actual decoded bind/pose samples; Pilot A already has three
winding edge mismatches, retained by same original index mapping. Direct
native edgeSheet winding itself is consistent. Thousands of direct native
strict self crossings show the problem is not the remap. All original BIN
prefix, other mesh attributes/indices, original animations/skins/materials
and non-selected panel rows are exact.

Actual 24 role/arm/pose readbacks use standard GLTFLoader and current rig
matrices. Pilot native rest, Walk_Loop step, Guard raised and Jump_Start
crouch. Willow native rest, stride, greet and one explicitly authored
diagnostic crouch stress on the same bones (not a native pose clip or
grounded IK). A/B/C all actual node matrices exactly equal in every matched
pose. Direct binary skin evaluation agrees with sampled actual Loader
world coordinates within 4.58e−16 m. Actual duplicated geometric rim
coordinates remain coincident. Actual strict self/body pairs per state:

| Role, arm | Rest | Step | Raised | Crouch |
|---|---:|---:|---:|---:|
| Pilot A | 20/0 | 23/72 | 22/0 | 60/148 |
| Pilot B | 5011/0 | 2466/0 | 1924/0 | 2096/0 |
| Pilot C | 5512/0 | 3128/0 | 2542/0 | 2673/0 |
| Willow A | 198/420 | 229/370 | 0/218 | 198/420 |
| Willow B | 1215/626 | 1217/1906 | 1462/0 | 1215/626 |
| Willow C | 1233/620 | 1257/1924 | 1478/0 | 1233/620 |

Pilot B/C remove actual step/crouch body crossings, and Willow raised
has zero body crossings. That benefit is real; it does not rescue self
intersection and garment shape. Willow rest native body contacts include
existing actual hands/shoulder pieces, candidate rest contacts include
new bodice and chemise. Neighboring garment pairs include intentionally
overlapping trims/seams, so raw count is not all defects. Original
neighbors already have many contacts. B/C total neighbor pairs decrease but
each actual pose adds hundreds (Pilot 683–862; Willow 610–1516) new
original-ID pairs, as detailed in posed receipts. The audit also
reports exact nearest actual body triangle distances at 162 fixed panel
vertices per sample (unsigned) and strict noncoplanar pair checks; no
continuous cloth simulation, coplanar/swept contact or whole surface
clearance guarantee. No production promotion.

![Actual standard Loader posed comparison](results/actual-posed-comparison.jpg)

## Why it failed: wide-wrap domain and capsule projection

Original inner surface center at the same ordinal longitudinal station
extends out beyond the straight chord of the two independently
arc-length-resampled borders by a median 56.8 mm Pilot and 77.7 mm
Willow. The omitted interior curvature is large compared to the optional
15 mm folds. In the actual B construction, before capsule projection
1,276/2,397 Pilot points and 867/1,188 Willow points miss the default 6 mm
proxy clearance. Sequential projection moves individual vertices up to
136.1 and 142.2 mm but leaves 172 and 74 below 6 mm; actual minimum
proxy clearance is −15.0 and −7.8 mm. Projection is only a conservative
heuristic and can move guide rails themselves. Original outer hem
two-way closest curve p95 deviates by 66.8/67.6 mm Pilot B/C and
133.4/133.8 mm Willow: corresponding trim becomes detached. Actual
ordinary render confirms collapsed/dramatically narrowed folds, visible
open rim, and dangling Willow trim. The study did not run a separate
without-proxy candidate or sweep capsule radii, so it does not isolate
every cause factorially or refute all possible localized two-guide methods.

Artist input cost was not an independent from-scratch trial: B/C reuse
dense measured original input rails (Pilot 282, Willow 198 scalars), no
additional hand-set role numeric values. The original A lower-bound
manual profile table entries are 212 and 30 respectively, excluding
other procedural constants; inherited source guides are not free new
artist work. No claim of actual from-scratch time/manual-effort saving.

**Practical recommendation:** Start with a local, visibly narrow panel
whose paired edge stations already describe its actual shape. Inspect the
straight chord against a visible/interior support and the true body
before adding folds. For a long cloth surface wrapping torso or legs,
provide explicit interior support rails or curved cross sections with
common sewn edges; use a coupled clearance method and actual posed
self/body/neighbor checks. Keep intended seam borders physically fixed
and check their matching geometry, then add shallow folds. The existing
local sample's successful static clearance does not establish applicability
to a broad wrap. A read-only prospective check on actual Willow narrow
Broad mantle facing r (30.18 mm median width, 892 tris) finds matched-row
chord error p95 5.81 mm and center median 5.40 mm, far smaller than broad
wrap. It is a candidate domain for a later test, not a generated new arm
or verified positive result here.

## Reproduce

Provide the exact ordinary baseline Pilot GLB from the role spatial-cage
study and Willow GLB exact from the role migration receipt. The input PNGs
are already stored once under the two role input trees. Existing
NumPy/SciPy/Pillow, Node/Three.js/esbuild and optional existing Chromium;
no installs. Shared exact GLB decode and CDP capture helpers from Q4/e4
are reused, not duplicated. Use a new disposable work directory:

    python replay.py --repo /existing/animake --pilot /exact/pilot.glb \
      --willow /exact/willow.glb --work /fresh/e3 --no-render

For expensive exact physical pose recheck without re-rendering, also
use --frozen-poses; it uses the archived original actual browser receipt
and exact decoded candidate GLB. Omit --no-render for a fresh real stock
capture, source contours, and physical audit. GPU edge rasters may vary;
the frozen original screenshots and actual receipts retain the original
measurements. Original actual execution scripts and minimal explicit
path adapters are hashed individually, not altered numerically.
No original/raw GLB, source-video or model backup is stored here.

## Actual native visible middle-guide follow-up (same question)

[Known-source CC0 Akane native sleeve](visible-middle-followup/README.md), same448T/60 native attachment rows and original native diagnostic posed joints. A strong two-border Coons surface; B adds one actually observed interior line (59 quantized 2D marks, 13 effective controls) with an independently qualified camera/visibility triangulation; not equal observed-data cost or a learned detector. Actual mean unobserved interior RMS6.595→1.762mm, mean held owner IoU87.19→95.51%, true seam-turn p95 error17.43→3.97°. B2/2 comparative, 3/6 absolute vs A1/6; B still has 15 new native self IDs, 9 new body IDs, one opposing facet and worst held IoU .707<.90. Original drawing-based Pilot/Willow broad wraps and second-run failures remain unchanged. Actual source-known native mechanism only, no full moving cloth/art acceptance. One [current reader](experiment.ipynb), [source qualification board](visible-middle-followup/source-sleeve-qualification.png), [method](visible-middle-followup/METHOD.md), [exact source/replay scope](visible-middle-followup/PORTABLE.md).
