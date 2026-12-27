# Observed-video fixed 3D sculpt, R33–43

The role retains the R32 fixed model as its default. These are optional
experiments built on its connected explicit legal topology and shared swept
hair, not new engines or an angle-dependent character. No video, image, frame
or external author's mesh is distributed here. Supply the two source videos
privately to reproduce calibration. These are separate potentially
AI-inconsistent source clips; the creator's separate result video was only
an aesthetic observation and never contributed to fit scores.

## Bare-head face

Freeze the previously fitted rigid common head pose and 32 accepted image
cameras (15 training angular bins/22 images, 8 holdout bins/10 images). The
raw clip has a discontinuity; no reliable +15..70° cameras were invented.
The lower-face anatomical RBF fit and eye landmarks preserve all 8602
actual head vertices and 16952 triangles in fixed coordinates. The local
R33 mask improves the real lower-face boundary MAE, fit 1.696→1.457%H
and holdout 1.630→1.386%H, but full-head boundary regresses from
1.801→1.846%H and 1.790→1.812%H. Do not describe it as globally better.
The balanced R33d plus fixed ocular field gives actual full head contour
1.80107→1.79581%H fit, 1.78992→1.77363%H held, and lower face
1.69620→1.61243, 1.63043→1.51186%H. Five full head poses independently
yield zero strict self-crossings, no topology changes. R33d actual portable
GLB contains 28 morph meshes and two standard animation clips; all morph
position deltas roundtrip exactly. The eye-only alternative improves near
iris centroid in the actual source cameras, but not overall silhouette.
Keep it as a diagnostic. The near-closed eye is not fully closed.

R39 whole lateral-ear soft shaping was rejected despite zero strict
self-crossings in all five poses: full-head fit 1.7958→2.0148%, held
1.7736→1.9466%. It stretched the side cranium. Next ear revisions should
locally sculpt the connected helix and antihelix, not pull adjacent cheek.
This rejected mesh is not a new default or active generator variant.

## Hair-side reference

Calibrate the independent 720x1280 hair reference video on visible iris
and skin landmarks under one shared roll/pitch/scale and bounded camera
trajectory. It returns along substantially the same side; no exact
opposite-side or back camera is inferred from occluded facial landmarks.
Nine accepted 10-degree bins: six fit frames 0,36,42,60,204,192; three
held-out frames 18,216,198. Refer to `fringe-observations.json` for four
approximate hand-clicked target tips; these are local source-visible
landmarks with ambiguous correspondence possible in generated video.
R40 fixed actual tip projection average Euclidean error 21.76→4.89px
on 23 training observations, 20.26→4.94px on 12 held-out observations.
R40 real 73 closed meshes, no degenerate triangles, each physical piece
strict self-crossing zero; the tested anterior face/skin region zero;
72/72 roots nearest other actual triangle within .03H. Retain the R40
independent checkpoint. It uses the same shared sweep and root extension
and still does not fully reproduce the target hairstyle. In particular
many forehead aperture IoUs are mediocre and worsened despite improved
tip positions. The result should not be described as a complete match.

A whole posterior compression (R41) greatly improved actual observed dark
rear-edge pixels but was rejected: posterior head/hair strict pairs in
the diagnostic region 165→653, and frozen hair crossed the new head 42
times in the tested visible anterior region. R42 individually constrained
posterior vertices on the actual rear skin ray sampler and rebuilt hair
against the fitted R33d head, restoring anterior zero and lowering the
posterior count to 184. This still introduced 19 additional posterior
pairs. R43 uses a stronger whole-cross-section cap and freezes originally
attached sections and adjacent rings. Root/scalp attachment is intentionally
overlapped; this is not a full inter-hair collision- or dynamics gate.
Every candidate uses fixed world-space guide/mesh data with no camera
state in shape generation.

R43 retains all 165 original exact (named ribbon, original ribbon
triangle, original head triangle) posterior contact tuples, 0 added and
0 removed against the same fitted head. It keeps 73 physical hair
entities individually strict-zero, anterior-face contact strict-zero,
and all 72 roots within .03H. The still-existing 165 contacts are **not**
a global collision-free claim. Actual observed dark posterior-edge MAE
at 132 fit rows across four observed angles improves 16.14→6.44 crop
pixels; the 66 held rows across two angles improve 15.30→8.61. The four
actual source-visible tips are 21.76→4.89px fit and 20.26→4.94px held.
R43 full standard GLB exact position/index, pigment, UV and four morph
targets roundtrip, 28 dynamic meshes, two animation clips. Source-side
similarity substantially improved, but frontal gap, iris line/shape,
ear cartilage and rear-layer detail remain incomplete. Do not call the
whole model a faithful reproduction. The independent 72-frame portable
turntable exposes several isolated pink lower hair fragments through the
back garment in R43 that were less prominent in R32; the R43 head/strand
contacts therefore do not prove whole clothing clearance. Keep R43 an
optional scoped research checkpoint, not final appearance.

## Reproduction

Run commands from the repo root with locally supplied visual reference
videos and a working standard Chromium browser. Paths below are
examples, not distributed data:

```sh
# Frozen calibration from the earlier dense-camera stage:
node tools/manju/check-layered-hair.mjs /private/r32
python tools/manju/calibrate-hair-cameras.py /private/hair.mp4 /private/r32/head-geometry.json /private/hair-cameras
STUDY_FRINGE=observed40 node tools/manju/build-hair-calibrated.mjs
CHROMIUM_PATH=/path/to/chromium python tools/manju/capture-hair-calibrated.py /private/hair.mp4 /private/hair-cameras/hair-cameras.json /private/r40-views
node tools/manju/check-layered-hair.mjs /private/r40 --fringe=observed40
node tools/manju/check-face-sculpt.mjs /private/r33d --face-balanced --eye-sculpt
node tools/manju/export-semantic-morph.mjs /private/r33d-portable --ear-retopo --face-balanced --eye-sculpt --layered-hair
node tools/manju/export-semantic-morph.mjs /private/r40-portable --ear-retopo --layered-hair --fringe=observed40
STUDY_FRINGE=observed43 node tools/manju/build-hair-calibrated.mjs
CHROMIUM_PATH=/path/to/chromium python tools/manju/capture-hair-calibrated.py /private/hair.mp4 /private/hair-cameras/hair-cameras.json /private/r43-views
node tools/manju/check-layered-hair.mjs /private/r43 --fringe=observed43
python tools/manju/check-hair-crossings.py /private/r43/mesh-audit-input.json /private/r43/head-geometry.json base/qa/strict_crossing_gate.py /private/r43/crossings.json --check
python tools/manju/check-posterior-contact.py /private/r32/mesh-audit-input.json /private/r43/head-geometry.json /private/r43/posterior-before.json
python tools/manju/check-posterior-contact.py /private/r43/mesh-audit-input.json /private/r43/head-geometry.json /private/r43/posterior-after.json
python tools/manju/check-hair-roots.py /private/r43/mesh-audit-input.json /private/r43/roots.json --check
node tools/manju/export-semantic-morph.mjs /private/r43-portable --ear-retopo --face-balanced --eye-sculpt --layered-hair --fringe=observed43
node tools/manju/build-morph-readback.mjs
CHROMIUM_PATH=/path/to/chromium python tools/manju/capture-portable-hair.py /private/r43-portable/semantic-rig.glb /private/r43-turntable
```

The posterior diagnostic checks actual original triangle pairs in
head-unit y −.12..+.43 and depth z<−.07, excluding the scalp cap but
deliberately retaining pre-existing embedded ribbon roots. Compare the
complete `contacts` sets of exact named mesh, original hair triangle
number, and original head triangle number against the same head; there
must be no new pairs before promotion. The generic exact narrow-phase QA
is reused unchanged. Coplanar/near-contact and global hair-to-hair overlap
remain separate problems. This role restriction is not yet a universal
cross-character collision policy.
