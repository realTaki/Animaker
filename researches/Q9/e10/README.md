# Q9/e10 — Native Willow layered secondary contact

[Open the executed notebook](experiment.ipynb) for the complete method, actual ordinary renders and measurements. **11/12 REJECT** — informative primary improvement, failed exact head-contact gate. The original native R49 role remains the baseline. This is a technical actual-character study and does not select artwork or update the role.

## Why this study

The registered Q9/e10/D16–D19 question is whether available secondary modeling/dynamics controls preserve real attachments and authored motion while improving collisions. Static panel geometry (Q9/e3), sleeve bend correction (Q9/e2), drawing-based hair layout (Q3/e8) and rig/export fidelity (Q9/e5) are different questions. PR #12's shared illustrative 60Hz yaw swing and three generic proxies are not this native animated role with its actual cloth. This trial isolates a single extra post-spring contact mechanism, not a full cloth solver or cloth-bonding/cache-splicing experiment.

## Actual data and intervention

- Original Willow R49 ordinary GLB SHA256 **3a81d9959714a92691ab2fdb69aae35304d35587ec9a7019f0e108cb8414d751**, 17,491,472 B, native source commit **1c842911703a8a41d2783cea5af1a0ae9c35b6e7**. Same original 215 meshes, 183,038 vertices, 326,632 triangles, 198 joint rig; 17 closed weighted locks and 85 existing secondary hair joints, plus actual layered moving coat, hem, sleeves and native attached strokes. This is prior technical native geometry, not the latest unrigged segmented-groom study or final art.
- Exact native source [base/motion/springs.ts](../../../base/motion/springs.ts), [Willow garment adapter](../../../tasks/willow/cloth/springs.ts), [native action](../../../tasks/willow/motion/demo.ts), with exact source SHA in [config.json](config.json). Compared all 151 original sampled keyframes on all 200 actual rotation/translation channels: zero scalar differences. All 909 original attributes and every index exact after reproducing standard r179 exporter normalization; the six pre-existing boot fold zero normals are handled by the original exporter, not changed in candidates.
- A: original damped secondary spring action. B: same motion followed by bounded four-sweep rest-relative capsule/actual carried garment sphere projection on the existing joint direction; only selected hair joint clip outputs replace original bytes. No topology, material, UV, rig rebind, weight, shape or body/garment choreography edits. This is a post-spring pose correction with the native simulation state restored each step, not a full hair/cloth finite-element integration. Same proxy setup for both; only B uses new constraints. Broad capsules and sparse samples deliberately approximate actual layers.
- Fixed 120 Hz authored step/turn/arm/stop, output ordinary 30 Hz at 0,+3,−3 m/s (the actual source already supports these velocities). All six frozen ordinary binaries are reproducible byte-identical from exact original inputs. Only one native role/action, not motion-captured physical ground truth or independent population.
- [Preregistered protocol](protocol.md), [initial lock](prereg-initial.sha256), [normal compatibility fix](prefit-repair.json), [proxy resource cap](prefit-proxy-cap-repair.json), [final source lock](prereg.sha256), [preheld decoration-label fix](preheld-label-repair.json), [preheld actual source lock](preheld.sha256). Norm and resource compatibility fixes happened before candidate/held data; six source boot normals' attributes are transformed by the exact upstream pinned r179 exporter method, not modified on asset. All method parameters, held frames and physical thresholds remain as predeclared. The deterministic capped actual observation packet uses 2,400 garment representatives from 6,930 initial voxel candidates, 2,176 cross-layer segment pairs and 12,281 garment constraints. Original fixed output budget is honored.

## Measured outcome

Held: frame indices 10,23,34,46,61,73,96,135 at native 30 Hz per condition. Rest frame0 and final frame150 separately. The [actual result](evaluation/result.json) uses complete ordinary GLTFLoader posed triangles across all 215 meshes (46 affected solids/ink) with conservative broad phase, original strict edge-interior predicate, no collision whitelist. No rest overlap is treated as safe merely for being present. Counts are pair occurrences, not counts of distinct or necessarily visible defects.

| Native wind | A primary positive dynamic free-hair excess | B |
|---|---:|---:|
| 0 m/s | 4,180 | 1,133 |
| +3 m/s | 5,164 | 1,372 |
| −3 m/s | 6,006 | 1,326 |
| All | 15,350 | 3,831 |

**75.04% lower primary excess**, meets 20% criterion. The full rigorous gate fails: seven new exact head strict pair occurrences, zero new apparel and self. All seven occurrences are the *same* original Explicit low polygon head triangle 11813 × Front cheek lock -1 solid triangle 906 at 2+2+3 evaluated states. Source longitudinal hair UV 0.357–0.375 lies in the original soft Head/hair weight transition 0.20–0.42, not the fully free region. The local region is lateral head near the ear, not a proven visible face defect. Fully Head-only affected root vertices and actual whole frame zero are point-exact. That makes protection of the **soft attachment transition** an important future hypothesis; this experiment did not implement or test that repair.

Actual max native chain-length change 0.0000111 mm, all active actual tips retain at least 86.71% of native peak motion, still-air final tip displacement ≈2.07e−12 mm vs A. Original ordinary non-clip bytes and all non-selected A/B clip bytes exact. Runtime: actual native 0.56–0.67 s per entire 5s sequence plus projection 7.49–9.03 s, repeat both arms exact, total original fit≈65 s; actual standard reader≈14 s; complete held evaluator≈235 s, 310,440KiB peak RSS. These host timings are one CPU execution and not human authoring effort. The true near-depth diagnostic samples 256 free intersection edge witnesses per arm at still-air frame46, three fixed camera directions: within 2mm of closest actual triangle at yaw 145° A 38/256 vs B 61/256. A smaller strict intersection count may move remaining contacts nearer visible surfaces; these are bounded different witness samples, not population estimates or full continuous visibility.

The actual stock render comparison uses the original matched A/B camera/light and subtle rear curl shifts. Source R49 aesthetics remain unchanged as a benchmark, so the result does not establish AAA art. Adopt rest-relative correction only as a local experimental option subject to actual deformed triangle contacts, attachment continuity, motion and visibility; the existing native spring path remains preferred for this complete fixture. Primary mechanism is useful, but the candidate is rejected without retuning.

## Reproduce

Use the exact historical canonical role source, regenerate/obtain the original local ordinary GLB with the verified source hash above, and the project's existing Node 22+ Three.js r179 and esbuild plus Python NumPy/SciPy. The portable driver verifies exact source files and every locked script, rebuilds the native source, actual 6 ordinary GLBs, standard loader positions and all fixed pair receipts, and checks exact scientific fields. It writes a new output directory (historical evidence stays immutable).

```sh
python replay.py --repo /path/to/exact/animake --asset /path/to/original/willow-wardrobe.glb --out /path/to/new-results
```

[Native fit freeze](fit/freeze.json), [reader receipt](actual/readback.json), [complete mesh contract](actual/mesh-contract.json), [actual result](evaluation/result.json), [head-pair identity diagnosis](evaluation/critical-head-pairs.json), [actual comparison](actual-comparison.jpg) and [figure capture receipt](fit/capture-public-receipt.json) document exact evidence. Source role GLB, six derivative GLBs, raw full pose arrays, proxy coordinates, exact all-pair NPZ lists and headless screenshot are reproducible intermediates outside this report. One current notebook embeds the exact compact stock comparison figure; no duplicated whole role data.

Reference basis: Müller et al., *Position Based Dynamics* (2007), https://doi.org/10.1016/j.jvcir.2007.01.005; Macklin et al., *XPBD* (2016), https://mmacklin.com/xpbd.pdf (different compliant constraint formulation; this intervention is PBD-like, not claimed equivalent to XPBD); official [VRMC springBone 1.0](https://github.com/vrm-c/vrm-specification/blob/master/specification/VRMC_springBone-1.0/README.md); the existing [method inventory](../../../references/modeling-method-inventory.md), D16–D19. Full native cloth simulation, intentional sewing bonds and overlapping cache splice validation remain separate future questions.

## Independent measurement audit

Independent actual ordinary geometry, sampled all recorded positive strict predicates and pair identities, no exhaustive negative broadphase rerun. 11/12 reject. Six actual clip-only GLBs; all 151x6 trajectory samples, 60 critical triangles, six entire 183038V frame23 arrays crosschecked; 911404 recorded strict predicates reproduced. 15350→3831 excess, 75.04% reduction; same new hair/head pair in seven held states (triangle11813/906), no new apparel/self. No rerender, no exhaustive negative contact or visibility sampler rerun. Contact pair in soft head weight transition is observed; protection hypothesis remains future. [Exact scope](independent-qa.json).
