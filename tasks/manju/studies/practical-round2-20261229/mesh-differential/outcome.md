# Manju: source-driven mesh-differential local adjustment of exact V5

**Partial local engineering evidence; whole-head/source art rejection.** This single prospective follow-up asks whether a measured prior-derived semantic eye/ear adjustment can be propagated through the actual editable mesh without the previous analytic field's sharp folds. The frozen source-only fit targets, original actual V5 whole native model, source historical camera roster, prior same-role geometry and all other role parts are the same. The previous analytic adjustment improved the measured eye/ear bboxes by about 68% but introduced 68 new >30° physical-edge angles, a worst +81.87° and 49 new named right-ear/hair crossings. This trial keeps the exact carrier topology and uses actual mesh differential plus physically admissible target amplitudes. It is a bundled method + amplitude/clearance constraint comparison, **not** isolated causal proof that the operator alone explains all gain.

## Qualified actual input and support
- Existing V5 final SHA `302184383203819dc9ba7c7410070392e0549be9c070b3765e5452c93eced19a`; actual old analytic candidate `acb7190cb1369861c570894744137173fe64bb8cac95e07ea065dc1f1d55edbf`. Native whole 34,824 triangles, 83 parts, original 48-joint skin + 10 native animation clips. Native exact physical skin989V/1904T, physical 24+24 optical rims; ear root support 16+16 actual skin vertices from original native contact triangles. Actual28 neck rim. 194 graph free vertices and795 fixed boundary/control/protected vertices. Source f175…235 historical alternating 7 train /6 regression (same approximate calibrated source gauge, already seen, no blind validation). Same frozen visible bbox measurement roster, no fabricated unseen correspondence. Actual original brow projected support not qualified within4mm (0/33 each), so brows remain exact, no fake attachment.
- True original V5 liner geometry clips are attached to actual original host skin triangles. Recovered exact original support for real 534 render vertices through all6 original native surface morph endpoints, max .063µm. Reuse original support, no recut/alpha. Original optical actual 24/24 rims share exact raw P including native endpoints, not arbitrary polygons. Real source/old prior shape not truth. No new source generation or source acquisition.
- **Actual physical ear-goal abstention** pre-fit: exact original native hair closed locks, local prior-fit ear shape path 0…1 step .05 conservatively checked at rest. Right ear maximum consecutive qualified λ=.10; at .15 adds14 native right-ear × left pink side-lock strict pairs. Left λ=.00; at .05 old same named contact count10→18. No hair displacement to conceal source discrepancy. These are baseline contact gates, not proof of continuous path or swept collision. Source left ear goal explicitly abstained, right limited. Both semantic ear/eye target controls remain in objective; no silent dropped result.

## Mesh-aware actual method
One physical sparse differential system, actual world triangle tangent bases and actual edge/face metric. Minimize adjacent actual triangle displacement-gradient jumps, modest membrane-gradient and displacement mass penalties; hard source-control ring/ear-root anchors and exact protected neck/lip/nose center/crown/outside graph anchors. Compute linear unit response for each source semantic target, actual native topology, then one SLSQP source train fit with hard discrete actual edge normal-turn/orientation/area guards across rest + each6 native original morph endpoint. Use actual source-only previous visual bbox targets as observed support; local shape inferred from prior actual geometry, no hidden source truth. Same source bbox function as previous; no held optimization. 8 iterations,33 objective calls, source support predicted mean20.98→18.94px. Amplitudes R eye .29845, L eye .16626, R ear .07354, L ear0 by prefit. The limits are evidence of tradeoff, not solver defaults or universal anatomical constants. Actual native target displacement peak 3.28mm, 271 raw skin rows. Native P/N and native morph target deltas on same graph, exact optical rings, original liner triangle barycentric support retained, original UV/I/weights/materials/clips all preserved.

Actual candidate frozen SHA `b96a50e830a8f3b1dbcd090719e733d4f29d44e4d2d5ea17617482079e29f66e`. True source-held:

| measure | V5 | analytic (reject) | mesh differential |
|---|---:|---:|---:|
| Eye visible bbox MAE (raw pixels, 5 observations) | 11.50 | 3.65 | 8.25 |
| Ear visible bbox MAE (raw pixels, 7 observations) | 27.93 | 9.14 | 26.46 |
| Whole bare head mean symmetric raw contour pixels | 6.301 | 6.501 | 6.235 |
| Whole bare head IoU | .94268 | .94197 | .94331 |
| Upper temple historical source support MAE | 8.718 | 13.093 | 8.621 |
| New >30° shared physical skin edge count | — | 68 | 3 |
| Shared edge >15° increase | — | 83 | 0 |
| Maximum true same-edge turn increase | — | 81.87° | 3.46° |

Mesh-aware **eye gate passes +28.26%, ear gate fails +5.24%** because source goal was physically limited. Source whole-ROI silhouette noninferiority and actual rest/all six original endpoint geometric constraint pass (native Float32 replay worst angular excess +.00084° within .01° explicit numerical tolerance). The old same-role head remains much nearer bare source silhouette (.97832 vs .94331) with its own native opening/motion/neck limitations. Source pixels/line art are approximate, not 3D truth, observed historical comparisons not blind. Whole head art still has the wrong eye/ear proportions, muzzle/temple geometry and original palette; mesh-aware small eye change avoids severe analytic folds but is not an artistic solution.

Final direct ordinary native GLB and 30-state physical checks are attached separately, with exact named-contact and triangle-ID differences. Physical noncoplanar strict gate cannot prove continuous/swept/proximity clearance. In rest there are 5 new triangle IDs and 8 removed within existing named head-hair contact families; do not describe the reduced aggregate as zero new triangle intersections. All original body/hair native resources preserved. Actual 77 unaffected parts native posed P exact across 31 states; 6 local parts edited, true anatomical union closed/preserved, actual original clip/morph/weights unchanged as bindings. No hidden teeth/eye alpha, no new asset dependencies, no additional fit.

## Actual replay
Same authorized local PHX source dependencies and previous private roles (see original practical round2 handoff). Exact source baseline and code lock retained, source-safe handoff excludes private source P/I arrays or binary GLBs; candidate native bytes remain in study root. All figures from actual GLTFLoader and actual CPU P/I at fixed cameras. Existing toolkit 09860945…, NumPy/SciPy/OpenCV/Pillow/Python3.14.4, native Node22/Three r179.1 and isolated Chromium SwiftShader CPU; no paid API/new installation. Original stage outputs unchanged.

```
PY=${ANIMAKE_REPO}/.venv/bin/python
cd ${ANIMAKE_MANJU_MESH_DIFFERENTIAL_WORK}
sha256sum -c prereg-initial.sha256
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 $PY preflight.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 $PY fit_mesh.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 $PY evaluate.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 $PY verify.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 $PY ../qa.py candidate-mesh-differential.glb candidate-qa.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 $PY peak_pair_audit.py
for k in held-bare body-bust expressions; do $PY ../capture.py "$k-config.json" "$k.png"; done
$PY reader_boards.py
```

Do not treat measurable improvement as whole-head acceptance. The actual build teaches that good base topology + source-informed controls enable tiny useful geometry corrections, yet large anatomical goal changes and fixed surrounding part clearance may require a better initial carrier or different independently validated representation. No further variant proposed here. The prior whole-head selection is another person's independent task, not combined with this result.
