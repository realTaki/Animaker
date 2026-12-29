# Q9/e6 — Fixed rest-space body-to-garment morph transfer
**Measured: A and B each 5/7 absolute, B 3/3 comparative. Strict reject.** Fixed bind is 12.64× faster than independent per-shape refinement, with almost identical shape/silhouette and no torso/body intersections, but new local self pair IDs and an undersized posed facet disqualify both.

## Actual source and qualification
Original planned check found no valid body size/control and paired garment in three original roles; no trial then, not a scientific failure. Reopened with creator-authorized CC0 original [Akane PC 1.1](https://booth.pm/ja/items/8861598) (minto_akayama / 山野重工赤山派閥独立支部, not external SDK/shader assets). Exact patch SHA26b728809cccd7aa3e8c7746a5b0a4c0dd6528cd22b1e80da375bc14348bed36, native FBX6dc8bfd74835e482f625a6a27843d2780a898153fef5a0a51de060bfe476e926. Actual fitted inner torso1814V/3506T separated from two actual glove components; original full body8435V/16732T. Whole original garment has 218 strict skin/garment pairs, all glove components (109 each), deliberately excluded in this scoped torso comparison; selected torso at neutral and both independently authored single axes skin/garment strict0. Actual source torso self10 existing near centre-front navel. Separate shape keys Chest_L and Spine_L genuinely alter body and garment; actual body control vectors cosine .004714; 128 original physical opening vertices; closest rest signed gap2.436–6.233mm. No original rig actions supplied; controlled actual native Spine/Chest X20/10° bending and Z15/10° lateral are diagnostic joint motions, not capture. Source body native two tiny negative skin weights (max4.049e−5) clamped and same positive renormalization in all source/A/B exports; garment no negative, preserves all active weight proportions and Float32 weights. Original file untouched.

## Frozen matched comparison
A and B share same neutral garment, source body geometry, actual body axis deltas, original triangulation/corner UVs, actual 107-joint rig and native positive normalized skin weights. No garment author key deltas in candidate input. B bind once to exact closest rest body triangle/barycentric and local frame offset; transfer each single full body key separately. A same B initialization, then six independent closest-current-surface signed-gap refit iterations per full endpoint, graph-Laplacian shape-preserving regularization on changes and same 128 fixed opening vertices. Both generate exactly two native standard glTF additive garment targets, no held refit. Source actual authored garment key deltas exported only after candidate seal; source historical qualification previously saw single-axis delta statistics/crossings, not combination outcomes. No new outfit or independent capture. Held .5/0,0/.5,.35/.65,.65/.35,1/1 × rest/bend/side, 15 states, four fixed visible owner cameras, measured actual source-native linear interpolated garment targets. 24 states including rest and training endpoints.
Prereg manifest fa2a0b9156a39f36e35ffad2ddcca18fb754dbfb98f3eb1c3d285d583c6f950c, one fit; actual A/B freeze precedes source garment-key evaluation. Detailed protocol and every state in reader/result.

## Measurements (actual exported native GLB)
| Metric | A independent refit | B fixed bind |
|---|---:|---:|
| Bind+2 endpoint fit wall |1.876391s|.148478s|
| Mean held vertex RMS |.175248mm|.175938mm|
| Worst held RMS |.311472mm|.313362mm|
| Worst held p95 distance |.717110mm|.721544mm|
| Actual corresponding opening worst RMS/max |.220758/.682148mm|.220758/.682148mm|
| Worst held p05 signed gap loss |.016092mm|.017787mm|
| Mean held visible owner IoU |99.948129%|99.948422%|
| Min held visible owner IoU |99.851035%|99.853849%|
| Mean held contour |.021315px|.021164px|
| Actual max torso×body strict |0|0|
| Actual max torso self strict |10|10|
| Max *new* garment self pair IDs |3|2|
| Worst actual corresponding facet area ratio |.113329|.110674|
| Actual opposite corresponding facet normals |0|0|
| Absolute gates |5/7|5/7|
| B comparative gates |—|3/3|

Source has ten garment self pairs in every tested native state. Totals no greater than source still hide changed actual pair identities, so G2 fails for both. Pose-native tiny facet ratio G6 fails (minimum ≥.25 prereg). Post-seal direct witness: actual worst native face209 original posed5.156mm², B.571mm², A.584mm²; new self pair centroids concentrated near actual centre-front navel. Both genuine physical failures even though no skin/garment crossings and excellent source correspondence. Stock GLTFLoader diagnostic front, oblique, profile, rear-oblique actual source/A/B render (neutral materials; no source textures) personally examined; source style and navel crease closely preserved and no obvious broad silhouette discontinuity. True stock vs CPU posed readback max 0.000049753mm across all render vertices on 12 actual view/shape/pose states. ShapePreview shows correct actual two morph weights and neutral repeat. All topology/UV/skin native readbacks exact (common normalized native positive W), source body unchanged across arms. Useful evidence for fitted underlayers with two comparable dimensions, not loose cloth simulation, new garments or measured author time. Strict rejection preserved.

## Implementation and replay
Source.py extracts the pinned native original; geometry.py and fit.py operate on sanitized candidate input; export.py ordinary native export; evaluate.py true reader; stock.mjs and stock-build.py/stock-cdp.py local capture. Same approved original archive and exact prior helper functions; no original model, texture, candidate GLB or native coordinate arrays publicly distributed. Candidate NPZ excludes source garment keys; source actual evaluator key export only after A/B freeze. Original source/fit dependency hashes, manifests and measured scalar result retained. Source.py accepts exact authorized donor-helper directory; evaluate.py accepts canonical repository and pinned raster.so. Stock uses existing Three.js/esbuild and one isolated headless Chromium capture. Actual technical visualization of CC0 source and independently authored output.
First consumer invocation used Python without websocket; second ordinary sandbox invocation could not open loopback; existing system Python package and approved isolated local loopback worked, no scientific code/fit change. Board font first invocation lacked DejaVuSans; finalization font fallback changed only reporting layout, exact result JSON hash unchanged. Raw stock screenshot and binaries privately retained. No repeat fit or changed gate.
