# Pilot: spatial quad-cage and local anatomical fields

This role study follows the three existing negative carrier repairs in
`tasks/pilot/studies/carrier-structure/`. Both fresh stages have **no legacy
head geometry, optics, ear, mouth or rig copied**. The ordinary old production
head exists as a comparison only. All six source angles come from the same
original AI-generated role video, with common fixed approximate camera
registration and one prior shared-depth-axis correction. The two original
oblique comparisons are same-video historical regressions, not unseen truth.

![Fresh source-based carrier](results/actual-board.jpg)

## Fresh continuous carrier
Original 409 control vertices/400 quads, joint spatial Catmull-Clark fit
through 4 silhouette views and global regularization. Actual CC1 GLB
1617 vertices/3200 triangles, exact one open neck ring (32 edges), Euler 1,
strict self-crossings 0. Actual fixed GLTFLoader silhouette ID errors in
eligible rows F/L40/L90/B/R90/R40 = 2.37/6.89/2.45/3.17/2.45/5.86 pixels.
Physical front-midface p95 normal turn 8.12°, maximum 13.66°.
The actual clay result removes prior major transverse shelf and vertical
brow trough, but the face is still blank, egg-like, nose absent, chin blunt
and throat transition relatively sharp. Retain as a scoped geometric
scaffold, not finished anatomy.

![Actual matched anatomy comparison](results/anatomy-actual-board.jpg)

## Local anatomical fields: negative visible result
A single actual CC2 refinement of the same cage (6433V/12800T), with nine
bounded C2 compact-support fields for visible side nose, chin, submental and
throat cues. Two extra source obliques f302/f433 are calibrated against the
unchanged upper skull only, estimated −72/+80 degrees, weakly observable
within 16.5-degree spans at 0.5px tolerance. Their cues receive lower weight;
original historical obliques f284/f449 remain excluded.

Actual standard GLTFLoader side local 24 observations: 11.625 to 2.542px
(78.1% reduction). General oblique regression 7.01 to 6.87 / 5.88 to 5.82px.
One connected mesh, exact original CC2 index and neck boundary64, no strict
crossing or inverted normals. However actual front/oblique nose develops
disconnected dimples and a sharp spike; underchin/tracheal region forms an
obvious pair of bumps/step. Four physical face-normal neighbor turns exceed
40 degrees (max56.44), while baseline max7.41 degrees. This visually fails
the locked anatomy gate despite numeric improvement. Preserve the smooth
scaffold only; no promotion to production.

![Actual same-camera lower face close-up](results/anatomy-actual-detail.jpg)

## Actual reproduction
Use the existing carrier-structure `replay.py --prepare-only` to stage
the pinned original source video, baseline GLB, capture scripts, exact
frame pixels, and cameras in a fresh directory. Run:
`python replay.py --work WORK --baseline-render /path/to/baseline-actual --prepare-only`
to verify actual registered source and original screenshot prefix, or omit
`--prepare-only` for full original fit and captures; omit capture with
`--no-render`. Canonical base QA scipy/numpy/Pillow/OpenCV, node_modules,
and the authorized existing Chromium are reused. Frozen source and
protocols are in `src/`; actual results and figures are in `results/`.
The original three GLB and candidate arrays hashes must match for exact
reproduction. The original actual pose/world/source capture is preserved
rather than manufacturing source truth. No binary model, raw video, source
mesh or data arrays in this package.

A clean source-only replay on the same PHX environment independently restaged
the original video, verified all 24 decoded RGB images and six exact registered
PNG files, and reproduced all three GLB and both candidate NPZ byte hashes,
plus both numeric result JSONs exactly. It did not repeat the already-recorded
stock browser captures.
