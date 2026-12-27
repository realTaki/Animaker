# Optional physical layered hair

Same role-specific R11 true semantic head, not a new face or a camera-conditioned model. The older closed-head and mantle renderer is retained as a separately reproducible baseline. New hair is a short root cap plus 72 separate closed swept volumes: 19 inner strips, 20 rose inner/lining and 33 outer strips. Source references are privately held generated-turntable visuals; only original 3D authoring guides, observed measurement parameters, code and tests are stored here. The reference full-hair clip is separate from the bare-head calibration. Its 0/49/76/138 comparison frames are approximate angles with common nominal scale and are not a proven jointly calibrated multiview pose. No source video or image is bundled.

The role JSON can be edited independently. The common `base/neutral-study/swept-ribbon.mjs` is the identical physical algorithm tested on two separate characters, with guarded degenerate input. It builds actual indexed rings, longitudinal quads, closed caps, surface orientation and curvature-limited transported cross-sections; `scratch/manju/layered-hair.mjs` applies character-specific guide geometry, root contact, fixed anatomical forehead clearance and fixed pigment. No view-dependent geometry, pivoted eyes, per-angle texture or billboard is introduced. The old long continuous mantle is absent from new hair. Hair volumes may deliberately interleave or overlap one another near the cap; no general cloth/hair contact, skinning, simulation, or all-object disjointness is claimed.

## Reproduce actual geometry and standard export

Use Node >=20 and NumPy/SciPy (see `base/qa/requirements.txt`). On a fresh checkout:

```sh
npm ci
python -m pip install -r base/qa/requirements.txt
node scratch/manju/tools/manju/check-layered-hair.mjs /tmp/manju-hair
python scratch/manju/tools/manju/check-hair-crossings.py /tmp/manju-hair/mesh-audit-input.json /tmp/manju-hair/head-geometry.json base/qa/strict_crossing_gate.py /tmp/manju-hair/crossings.json --check
python scratch/manju/tools/manju/check-hair-roots.py /tmp/manju-hair/mesh-audit-input.json /tmp/manju-hair/roots.json --check
node scratch/manju/tools/manju/export-semantic-morph.mjs /tmp/manju-portable --ear-retopo --layered-hair
node scratch/manju/tools/manju/build-layered-hair.mjs
```

The optional private reference visual evaluation is generated using `scratch/manju/tools/manju/capture-layered-hair.py <private-visual-video> <output> --turntable` with installed Chromium/Playwright/Pillow/NumPy/FFmpeg. The generated turntable is silent. The internal 72-angle geometry-invariance test changes the camera without modifying any physical hair geometry.

## R21 verified candidate, not art completion

- 73 closed, consistently oriented solids, 60,400 actual triangles, no degenerate triangle.
- Against the real neutral ear-retopo head: 0 strict crossing pairs inside each solid, 0 strict head-versus-hair crossing pairs in the explicit critical anterior face domain. The original densely swept attempt had 1,197 intra-solid pairs and 297 anterior contacts. Using the same guarded sweep as Willow plus role-specific removal of folds and collision-normal guide edits yielded closure and zero in these tested domains. Strict tests exclude shared indices, coplanar/tangent contact. Root overlap and non-critical hair-on-hair overlap are not asserted zero.
- All 72 true root rings have at least one sampled point within .03H of another actual mesh triangle; this is a proximity indicator, not a bonded or welded seam, and no universal gap proof.
- A standard binary GLB (7,722,372 bytes; SHA256 `c52e529b59b312665b6707314f4c58d3f5334ce989e0e62897f53ef76d78c3e0` in the R21 original export environment) contains the same 73 actual solids. Standard GLTFLoader index, POSITION and color readback is exact, previous 28 animated facial meshes and 4 POSITION targets plus Blink/Mouth clips remain; standard mixer drives all 28. The outlines have physically reversed winding for portable front culling. No skeletal attachment or physics is implied.
- Independently validated earlier strict R18 geometry, and R21 exact self-crossing, anterior contact and root gates run again with the shared final guarded sweep after refining nine observed rear rose blade points. This is a reusable structural checkpoint. The reference still differs substantially in temple silhouette, front lock shape, dark rear separations, pigment rhythm and isolated rose tip geometry. Side and rear depth are actual authored 3D; single-view measurements do not resolve all occlusion or generative reference discrepancies.

## R25 optional visual refinement

R21 is a separate frozen commit. A real visible-part diagnostic raster identifies the too broad right temple blade; the R22/24 role-specific fixes narrow this actual ribbon, preserve rooted assembly, refine four long inward-fanning side curls and adjust the first left root from observed strict intersections. The exact guide coordinates can be reproduced with the committed role scripts against R21. Neither the shared sweep nor the semantic face is replaced:

```sh
git show f20f5e76f2773c3664d7683e5204dc8c54f28e22:scratch/manju/layered-hair-guides.json > /tmp/manju-R21-guides.json
python scratch/manju/tools/manju/shape-temples.py /tmp/manju-R21-guides.json /tmp/manju-R22-guides.json
python scratch/manju/tools/manju/shape-front-hair.py /tmp/manju-R22-guides.json /tmp/manju-R24-guides.json
```

The 73 body POSITION and triangle-index arrays are *identical* between R24 and R25 (canonical mesh-input SHA256 `76ca5551fbfdbd4758dc5524c9288e7b34cbe36937e56883e0b0aad71836a5b3`, 60,400 triangles). Critical anterior skin-vs-hair strict gate 0, per-solid strict gate 0, root proximity 72/72; measured with the actual Float32 head triangles. R25 introduces static anatomical pigment and narrow true surface ink strips plus sharp highlight polygons clipped directly on the actual triangular faces; these are decorative overlays, not extra hair solids or camera splats. 92 decoration meshes (33 reversed outline shells, 19 surface ink strips, 40 small pigment patch meshes), 31,057 total triangles, no nonfinite/zero-area triangles. Their scope is nondegeneracy and exact ordinary export, not independent watertight physical volume.

The R25 standard GLB is 7,874,568 bytes; SHA256 `d6215e69a987c5ff96d38ae899263b0b1807ab464a8319d0cda1f018d04f198b`. Actual standard GLTFLoader reads back all 73 physical meshes' indexed geometry and color exactly, as well as all 92 decorative meshes' positions, indices, pigment and culling; the 28 existing facial morph meshes, four position targets, Blink and Mouth clips and standard animation mixer are retained. Independent binary validation additionally compared R24 and R25 and confirmed all physical transforms, positions and indices unchanged, with only 41 physical meshes' vertex colors changing. No skeletal binding, hair simulation or general assembly collision clearance is implied.

For a silent real standard-loader 72-view turntable (only exported GLB is loaded):

```sh
node scratch/manju/tools/manju/build-morph-readback.mjs
CHROMIUM_PATH=/path/to/chromium python scratch/manju/tools/manju/capture-portable-hair.py /tmp/manju-portable/semantic-rig.glb /tmp/manju-hair-turntable
```

The actual side/rear visual reference remains imperfect: the ear-side rose panel is straight and bright rather than a slender curved wedge; dark rear strands lack the natural broad central V and the rose tips remain fan-like. Front hair still leaves different forehead gaps and the main shape is too thick. These are shape and design limitations, not evidence against the fixed physical sweep or proof of complete reference likeness.

## R32 topology-preserving root and material refinement

R25 is frozen independently. A real visible-part raster located the two too-straight rose side panels as inner rose curtain ribbons 0 and 11; the latest shape narrows/curves these panels and gives the darker upper region an anatomical pigment. The near-side and reverse-side main long lock roots had a visible cut-open-looking rectangular start. Re-sweeping either altered already cleared old geometry (new strict face pair regressions), so R32 preserves each actual R25 swept body's exact old position and index coordinates. It removes only the old root cap and transports three new true rings from the actual existing root section to the crown, then closes the new cap. The other two shorter primary locks preserve their original accepted geometry instead of creating unnecessary extra extensions. Source measurement remains from approximate generated reference poses; this is a controlled local improvement.

The role data can be reproduced from frozen R25:

```sh
git show 3b75749e85d4590aa462dfda6870da3239293b0b:scratch/manju/layered-hair-guides.json > /tmp/manju-R25-guides.json
python scratch/manju/tools/manju/shape-hair-joins.py /tmp/manju-R25-guides.json /tmp/manju-R32-guides.json
node tools/qa/check-root-extension.mjs
node scratch/manju/tools/manju/check-root-extension.mjs
```

For each actual left/right primary lock independently: 444 old ring POSITIONs and old terminal exactly preserved; 876 old directed non-root triangles remain exactly after index shift; only 12 old root cap triangles replaced by a new connected cap with 36 added ring vertices. All 446 old authoring UV values, all 446 actual portable mesh UV pairs, 445 actual old body+terminal color vertices, and the 50 old mesh-surface ink vertices and their indices are exactly retained (the ink now samples the persisted old t-coordinate, not the length of the new ring array). The new root UVs deliberately copy the old starting ring, so the old texture is never rescaled. An explicit new-root island may be authored later; no complete texture unwrap, tangent frame, skinning or physics is implied. The common topology operation is separate from the shared sweep, accepts its direct flat UV layout or explicit paired UV adapters, preserves old UV layout, excludes stale section metadata and rejects unsupported per-vertex attributes rather than silently dropping them. Actual standalone base fixture and exact Python strict triangle test pass. Its module SHA256 is `3ccfcf34b5ce2711c88ba21ee2ea569419d1951b0167c801da7ab1c598db41d4`.

Final R32 test domain: 73 actual closed physical solids with 60,544 real triangles, zero strict intra-solid and critical anterior head/face crossings; 72/72 roots have one true nearby sampled other-mesh triangle within .03H. 92 decorations, 31,201 real decoration triangles, all finite and non-degenerate (not physical watertight volumes). Standard GLB size 8,265,208 bytes, SHA256 `7bec71b01d9cf2959b2a2bb47f021f9f8425284ef4741bf287a10ffae5312c39`, includes TEXCOORD_0 on all 73 physical hair meshes, with exact ordinary GLTFLoader index/POSITION/COLOR_0/UV readback. All 92 decorated geometry/material readbacks, 28 existing expression meshes, four targets and Blink/Mouth clips with ordinary mixer are retained. All source videos and screenshots remain outside this repository. The root and side rose shape read cleaner, but forehead hair shape, upper temple gap, rear central V, facial silhouette and ear/garment style still differ from reference. This is a structural/material and local visual candidate, not art signoff.
