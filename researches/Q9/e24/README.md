# Q9/e24 — Periodic skirt section surface and actual pose-aware clearance

**Status: strict 4/8 rejected for both arms; no incremental clearance effect.** The actual CC0 source is Sick v1.1 by MITUBASINA, [official catalog](https://booth.pm/ja/items/8664885). This matched 675-vertex/1,259-triangle native garment demonstrates a useful coarse silhouette, not a faithful pleated skirt. The original external assets, shaders, native geometry, weights and source-fit arrays are not redistributed here. Actual derived diagnostic source views and scalar/analysis receipts are included.

## Question and comparison
With an actual waist/hem interface and source material chart, can adding native posed body-surface clearance to the same periodic regularized shape function improve physical fit without sacrificing held shape? Given 91 real boundary vertices, known actual original topology and native skin, A uses 106 qualified real-source observations (580 quantized 2D marks from 12 calibrated views, source-known visible marker identity). B uses the same 72-vector control family, same objective/data and actual native body, panties and socks as a single fixed radial-clearance constraint set in three developmental states. No true hidden source skirt coordinates enter fit. The original body and garment FBX share a 77-joint union; original skin weights normalized without dropping fifth/sixth influences. The original has no native animation stacks, so diagnostic joint rotations are controlled native-rig states, not motion capture.

## Measured result
A's actual 1,655 mutable near-surface rows already meet the +1mm clearance gate in all three development poses (minimum sampled total gap1.477mm, mutable1.654mm); B returns exact zero parameter change. Native A and B GLBs are byte-identical (702d5155…). Every actual 40 held view/pose measurement is a duplicate across arms by construction; do not treat them as independent results.

| Predeclared gate | A and B | 
|---|---|
| G1 native interfaces/attributes | PASS, waist/hem posed gap0; actual I/UV/full8 J/W and untouched body/cloth exact |
| G2 source-relative strict physical pairs | PASS, 0 new self/body/panties/socks/cloth across 5 native states; 7 source self pairs in right-back resolved |
| G3 true unseen interior | FAIL, max RMS7.030mm >5; p95 12.802mm >10 |
| G4 held visible source | PASS, mean IoU97.995%, min96.729%, mean contour1.939px |
| G5 actual facet geometry | FAIL, min area .063<.25, 108 facets >90° away from matching actual source facet |
| G6 native attachment-band turn | FAIL, p95 12.988° >10 |
| G7 observed control accuracy | FAIL, actual RMS5.407mm >3 |
| G8 native readback and static stock | PASS, full8 max CPU delta .000123mm, native return ≈.000000025mm, stock static geometry hashes exact |

Primary B contact reduction is **not applicable** (0→0 new targeted contact pairs; no B change); noninferiority is a tautology here, not positive evidence of robust pose correction. Actual source-relative normal diagnostic localizes 101/108 opposing facets to actual source fold-adjacent faces (source geometric edge turn ≥45°), all 108 centered at y600–736mm; original sharp pleats are visibly lost/melted despite envelope overlap. Approximate coarse garment scaffolds and accurate physical contact should not be used as complete shape or manufacturing criteria. A useful next hypothesis is phase-aware angular material folds observed across several views, tested separately and not asserted here.

## Scope and practical lesson
- Preserve authored attachment/skin/UV separately from estimated cloth geometry. Use a genuine periodic material domain, inspect fold phase and native facet turns, not only outer silhouette.
- Add pose-clearance constraints when observations expose a genuine clearance need. Do not force a contact artificially to make a comparison favorable. Exact native source-relative strict pairs and visual quality are separate diagnostics; strict checks do not prove continuous absence of contact, coplanar overlap or tangency.
- Source truth and oracle labels make this a controlled actual-source mechanism study, not full image-only skirt reconstruction or an annotation algorithm. Native full8 standard GLB is retained and CPU posed readback tested. Ordinary stock GLTFLoader screenshots use explicit exact CPU-native posed static snapshots (not a claim that the renderer consumes all eight skin weights).

See the frozen protocol, source qualification, exact candidate/fit manifests and actual reader notebook. A first stock shell invocation failed due to snap sandbox process tracking and the selected numerical venv lacked its CDP WebSocket module; an authorized fresh headless profile with the installed system Python loaded the same sealed snapshot HTML and exact hashes. No geometry, fit, quantitative gate or held metric changed.
