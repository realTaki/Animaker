# Optional physical layered hair (R21)
 
Same role-specific R11 true semantic head, not a new face or a camera-conditioned model. The older closed-head and mantle renderer is retained as a separately reproducible baseline. New hair is a short root cap plus 72 separate closed swept volumes: 19 inner strips, 20 rose inner/lining and 33 outer strips. Source references are privately held generated-turntable visuals; only original 3D authoring guides, observed measurement parameters, code and tests are stored here. The reference full-hair clip is separate from the bare-head calibration. Its 0/49/76/138 comparison frames are approximate angles with common nominal scale and are not a proven jointly calibrated multiview pose. No source video or image is bundled.

The role JSON can be edited independently. The common `base/neutral-study/swept-ribbon.mjs` is the identical physical algorithm tested on two separate characters, with guarded degenerate input. It builds actual indexed rings, longitudinal quads, closed caps, surface orientation and curvature-limited transported cross-sections; `reference/manju/layered-hair.mjs` applies character-specific guide geometry, root contact, fixed anatomical forehead clearance and fixed pigment. No view-dependent geometry, pivoted eyes, per-angle texture or billboard is introduced. The old long continuous mantle is absent from new hair. Hair volumes may deliberately interleave or overlap one another near the cap; no general cloth/hair contact, skinning, simulation, or all-object disjointness is claimed.

## Reproduce actual geometry and standard export

Use Node >=20 and NumPy/SciPy (see `base/qa/requirements.txt`). On a fresh checkout:

```sh
npm ci
python -m pip install -r base/qa/requirements.txt
node tools/manju/check-layered-hair.mjs /tmp/manju-hair
python tools/manju/check-hair-crossings.py /tmp/manju-hair/mesh-audit-input.json /tmp/manju-hair/head-geometry.json base/qa/strict_crossing_gate.py /tmp/manju-hair/crossings.json --check
python tools/manju/check-hair-roots.py /tmp/manju-hair/mesh-audit-input.json /tmp/manju-hair/roots.json --check
node tools/manju/export-semantic-morph.mjs /tmp/manju-portable --ear-retopo --layered-hair
node tools/manju/build-layered-hair.mjs
```

The optional private reference visual evaluation is generated using `tools/manju/capture-layered-hair.py <private-visual-video> <output> --turntable` with installed Chromium/Playwright/Pillow/NumPy/FFmpeg. The generated turntable is silent. The internal 72-angle geometry-invariance test changes the camera without modifying any physical hair geometry.

## R21 verified candidate, not art completion

- 73 closed, consistently oriented solids, 60,400 actual triangles, no degenerate triangle.
- Against the real neutral ear-retopo head: 0 strict crossing pairs inside each solid, 0 strict head-versus-hair crossing pairs in the explicit critical anterior face domain. The original densely swept attempt had 1,197 intra-solid pairs and 297 anterior contacts. Using the same guarded sweep as Willow plus role-specific removal of folds and collision-normal guide edits yielded closure and zero in these tested domains. Strict tests exclude shared indices, coplanar/tangent contact. Root overlap and non-critical hair-on-hair overlap are not asserted zero.
- All 72 true root rings have at least one sampled point within .03H of another actual mesh triangle; this is a proximity indicator, not a bonded or welded seam, and no universal gap proof.
- A standard binary GLB (7,722,372 bytes; SHA256 `c52e529b59b312665b6707314f4c58d3f5334ce989e0e62897f53ef76d78c3e0` in the R21 original export environment) contains the same 73 actual solids. Standard GLTFLoader index, POSITION and color readback is exact, previous 28 animated facial meshes and 4 POSITION targets plus Blink/Mouth clips remain; standard mixer drives all 28. The outlines have physically reversed winding for portable front culling. No skeletal attachment or physics is implied.
- Independently validated earlier strict R18 geometry, and R21 exact self-crossing, anterior contact and root gates run again with the shared final guarded sweep after refining nine observed rear rose blade points. This is a reusable structural checkpoint. The reference still differs substantially in temple silhouette, front lock shape, dark rear separations, pigment rhythm and isolated rose tip geometry. Side and rear depth are actual authored 3D; single-view measurements do not resolve all occlusion or generative reference discrepancies.
