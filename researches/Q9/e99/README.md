# Q9/e99 — Can a nonmonotone bilateral depth term improve the native anterior knee?

**Scoped negative comparative result.** Both A and B pass the eight absolute isolated-chart thresholds, but B passes only two of four comparative gates. Prefer A for this measured local chart, not a whole-knee/base model adoption. The extra B term fits the existing sparse observations substantially better but generalizes worse to separate actual native depth and bilateral asymmetry.

## Source and controlled comparison
Actual SiroinoSotai creator CC0 native PC body, original FBX SHA 73aa62ee0a8805cda3a1649ffffb4a4899412f4da60bd206787602c7c19af0b0, original extracted source 0f3c04fd75dedd1685e6710afc5fcc9523c42528750325708332d44f1af488f3; 8,421 physical vertices / 16,704 triangles. Original archive Q9/e13 and prior legitimate source audit unchanged. Source-only qualification 5/5: 21 actual anterior +Z first-hit observations around LowerLeg_L bind center, source left−right gap −6.801 to +3.008 mm changes sign. Actual native chart is 36V/49T, positively projected oriented Euler1 disk, one 21-edge boundary, no nonmanifold/winding or projected positive area overlap. Same source chart x/y and ordered F supplied to both (explicit known source chart oracle), native Z withheld from fitter except 21 genuine ray observations. Actual control A = [1,v,v²,v³,v⁴,u,u²,uv,u²v]; B replaces v⁴ with uv². Equal nine coefficients and same ordinary unweighted least-squares solve, u=x/15,v=y/35, x/y in millimetres. A condition20.51, B8.39; no regularizer, no tuning. Exact same topology from original source chart; candidate is a standalone open indexed geometry fixture, not a whole integrated skin/body model, not RGB-only or occluded depth recovery.

| Actual measurements | A | B |
|---|---:|---:|
| Train 21 direct source depths RMS (mm) | .9540 | .3979 |
| Held 24 new actual full-source first-hit ray RMS (mm) | .5232 | .6358 |
| Held bilateral depth gap RMS (12 pairs, mm) | .7687 | 1.0127 |
| Native source same36 vertex error RMS (mm) | .6314 | .7503 |
| Native source same49 actual facet angle P95 (deg) | 8.352 | 9.248 |
| Native area ratio range | .865–1.066 | .882–1.066 |
| Worst of five actual native projected mask IoU | .95305 | .96646 |
| Worst actual common-depth MAE/P95 (mm) | .7044/1.7217 | .7869/2.8532 |
| Absolute gates | 8/8 | 8/8 |
| B comparative | — | 2/4, reject |

Both preserve exact binary ordered I and expected float32 P after actual GLB write/readback; same projected chart XY, exact graph connectivity and no reversed facets/projected overlap. The actual CPU 256² orthographic raster fixed front and four further yaw/tilt cameras shows very small surface differences, and B's silhouette masks are slightly better, **but actual depth errors are worse in all five projected views**. True held ray RMS worsened21.52%, paired gap31.73%; the added quadratic transverse/axial interaction overshoots the genuine middle knee bilateral gap and loses some axial centerline shape (the swapped v⁴ term). This is one fixed equal-rank basis exchange, not proof that asymmetry is bad, nor that a particular higher-dimensional or better-observed family would fail. No further fit and no output promotion. Visual evidence actual isolated source-native triangles and candidate native GLB readback with wire/depth plots. Front mask is effectively pre-determined by same native x/y chart. No claim about stitched seam, skin weights, authored animation, surfaces outside this chart, whole anatomy, artistic acceptance, source tracking or practical pose contact. Actual source and candidate arrays retained privately.

## Custody and real execution resources
Q9/e99 compute moved to Dot own cloud, host304b30758f0a x86_64. Original CC0 source and full NPZ retained unchanged in authorized PHX. Minimal exact seven source arrays and provenance got transferred via private Library, tar SHA eaadb318eab5b19bd2c37c01c191c0cdee606a697287c97406f4d4f41a1c4cad, 701,978 bytes; destination verified source hash and all four files. PHX only extraction and later compact custody, no fits. Single BLAS/OMP thread, no new install or Blender. Actual qualification .472s peak31.3MiB, fit .166s peak23.1MiB, held evaluation .714s peak44.9MiB, first boards4.714s peak117.3MiB. First timer command missing /usr/bin/time, no source computation; same frozen qualifier ran under stdlib resource timer. Fit freeze 20:31:44 UTC, held complete by20:32:10 UTC. Source transfer, code authoring, escalation waits and review are separate wall time. Board first caption cropped; label-only presentation derivative from exact saved evidence, no candidate or raster/metric changes. One executed notebook reader (manual Python cell execution, no nbclient/nbformat installed), actual code outputs and two actual image embeds.

## Reproduction
Verify original source hashes and run extract-minimal.py on the exact private source; source-only scipy/numpy geometry qualification via qualify.py, final prereg before fit.py; freeze joint candidate NPZ/GLB/fit-receipt before evaluate.py. Then boards.py and label-only board derivative from actual frozen results. CLI commands recorded in timed receipts. Private source package, source-observation-private.npz, actual native candidate files and actual raster NPZ are available separately in verified PHX custody, not part of canonical source-safe files. No canonical defaults changed.
