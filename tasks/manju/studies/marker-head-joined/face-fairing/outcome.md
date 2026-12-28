# Manju marker carrier: anchored depth fairing (rejected)

One bounded prospective local refinement of the actual rejected marker-head joined shell at the preceding role checkpoint (9705db0c563539ff6a0a61bef2bd74c777cdde88). This is one actual role-study continuation, not a new Q/e or an accepted asset. The face has no physical eye or mouth openings or ears. The source is the same real user-provided AI film, not an independent identity, ground-truth camera or ground-truth 3D shape. The 13 shape-only held views are the original frozen camera split and historically viewed source, not freshly acquired holdouts. The separate neck study uses its own candidate and is not merged into this one.

## Method and outcome

The actual input GLB has 5,329 raw / 5,114 exactly welded vertices and 10,224 triangles. A symmetric cubic 5×6 B-spline depth-offset field with a compact quintic ramp leaves X,Y, all indices, UVs, materials, the central profile, back and neck unchanged. Eleven real visible f000 reference eye/mouth proxy locations map to the original frontmost triangles in the existing camera, not true 3D feature positions. The solver preserves their barycentric points exactly (11 independent equalities, 19 degrees of freedom after constraints). It minimizes old weighted physical slope discontinuity, displacement and training silhouette-support penalties; no held masks are read by the fitting stage. One bounded least-squares solve moves 406 raw positions (limit .012H), transports 548 incident-fan stored normals; remaining positions and normals stay exactly as specified. One candidate, no refit.

| Actual matched measure | Original marker carrier | One fairing | Predetermined verdict |
|---|---:|---:|---|
| Medial 132-edge facet turn p95 | 26.363° | 24.992° | FAIL (5.20% lower, required 10%) |
| Broad 789-edge p95 | 14.243° | 13.666° | PASS |
| Support boundary 370-edge p95 | 12.773° | 13.651° | diagnostic |
| Worst new boundary turn increase | — | +11.006° | FAIL (limit 5°) |
| Brow medial 40-edge p95 | 29.967° | 25.931° | diagnostic |
| Muzzle medial 46-edge p95 | 27.127° | 25.122° | diagnostic |
| Qualified train mean contour, ear omitted (21) | .867077 px | .880920 px | reported |
| Qualified shape-only held mean contour, ear omitted (13) | 1.333978 px | 1.330198 px | PASS |
| Qualified held mean contour, all observable to chin (13) | 1.555321 px | 1.551838 px | PASS |
| Qualified held mean IoU, ear omitted | .980291 | .980383 | PASS |
| Qualified held mean IoU, all observable to chin | .977614 | .977690 | PASS |
| Worst qualified held contour increase | — | .026781 px | PASS |
| Physical gate | original closed shell | exact topology and protection, no tested defects | PASS |

**Strict decision is 3/5, FAIL:** physical, broad and held silhouette pass; required medial improvement and maximum boundary regression fail. The physical gate tests actual exported triangles (same 5,114 weld positions by source correspondence, same 10,224 faces, Euler 2, positive volume .394449 H³), 0 tested strict crossings, degenerate, open, over-shared, wrongly oriented or >170° folded edges; minimum matched facet dot .987835, minimum area ratio .829190. Maximum actual proxy displacement 7.51e−9H. Stored normals remain unit to float precision. These are mechanical constraints, not visual acceptance.

The actual common-light CPU raster board is derived from standard GLB readback; the original metrics re-render exactly at all six shown cameras. It is not an independent stock-viewer demonstration, and the sparse wire is the original actual radial lattice sampled every third line, not a newly designed low cage. Visually, the front and both obliques show small softening of the brow or muzzle only. The same swollen, almost embossed medial eyes/nose/mouth and closed blank face remain; no credible art improvement. The reference's continuous cheek and recognizable lid/mouth architecture remain unsolved. Reject as a role-art candidate. Do not combine its geometry with the independent neck candidate.

## Post-fit geometric explanation

The worst additional boundary turn is on actual shared welded edge **[2524,2525]**, adjacent native triangles 2232 and 7343, x=0 and height down=.785681H, at the center/front of the muzzle transition. Both endpoints lie outside the support and their positions are exactly unchanged. The adjacent third vertices move backward by .00406736H and .00385636H on opposite sides of the centerline. The actual shared-edge turn increases 16.222989→27.229346°; the next three worst boundary increases (8.386°,7.067°,6.113°) are also centerline edges. The previously steep inner-brow facet remains 47.982→46.134°.

This pinning causes a discrete cross-center derivative regression despite the continuous analytic C2 ramp. The concrete limitation is sampled adjacent triangles spanning the zero-to-active ramp on an existing radial lattice; exact position pinning does not imply a common transverse tangent plane. A subsequent structurally different method should plan the actual discrete first two bands and preserve/control common transverse derivatives and adjacent curvature, together with meaningful eye/mouth surface topology. This is a hypothesis from this case, not proof of a successful method. No additional shape fitting was performed.

## Exact evidence and reproduction

The original fit/evaluation source and locked protocol stay byte-exact. [result.json](result.json) is the complete actual held/physical result, not an estimated result. [candidate-freeze.json](candidate-freeze.json) contains the exact original fit and candidate hashes; [posthoc-diagnose.py](posthoc-diagnose.py) and [posthoc-diagnosis.json](posthoc-diagnosis.json) re-read the same completed two GLBs only. The actual board is one ordinary source/neutral clay/wire/contour analysis figure; no raw mesh or private anchor arrays are archived in this extension. The previous role checkpoint has the original acquisition, importer/evaluator and replay lineage; use the exact local outputs produced by that existing replay (or equivalent byte-identical historical files), not a substitute.

Historical dependencies: Python 3.14.4, NumPy 2.3.5, SciPy 1.17.0, Pillow 13.0.0; one CPU thread. Existing role archive pinned-sources.json records historical renderer and QA dependencies with reachable Git blobs (renderer commit a0f1797e3c1d7fb531d0ba9e1834b042f156549c, QA commit bc788d5c90b3716518ab97450f881aae9d00f459). Source film SHA 3704afe9090198e4706e040338104d42416a4579e2a8ede9308501d397c630b6. All actual external input hashes are declared in protocol.json. Obtain the original marker marker-head-joined.glb, preflight.json, evaluation-only acquisition.npz (the original acquisition contains RGB/masks), baseline actual-evaluation.json, original Q2/e17 Manju notes, original renderer and original QA modules.

For input verification only, use the command below with a fresh output directory omitted. To explicitly reproduce the historical fit/evaluation, add --replay-out /path/to/new/empty-or-absent-dir. This wrapper checks all inputs, reconstructs the private anchor map, compares actual candidate hash against the immutable historical candidate, and checks numerical/visual readback against the archived result. The original experiment was executed once; the packaging wrapper input verification has been exercised, but the entire solve has not been repeated. Runtime/timestamp differences are not used as geometric evidence. A byte mismatch stops the wrapper; it does not reroll a fit.

    python replay.py --input /path/marker-head-joined.glb --preflight /path/preflight.json --notes /path/Manju.json --acquisition /path/acquisition.npz --baseline-eval /path/actual-evaluation.json --renderer /path/render-actual.py --qa-dir /path/qa
