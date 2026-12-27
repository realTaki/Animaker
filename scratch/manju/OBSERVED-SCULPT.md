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
node scratch/manju/tools/manju/check-layered-hair.mjs /private/r32
python scratch/manju/tools/manju/calibrate-hair-cameras.py /private/hair.mp4 /private/r32/head-geometry.json /private/hair-cameras
STUDY_FRINGE=observed40 node scratch/manju/tools/manju/build-hair-calibrated.mjs
CHROMIUM_PATH=/path/to/chromium python scratch/manju/tools/manju/capture-hair-calibrated.py /private/hair.mp4 /private/hair-cameras/hair-cameras.json /private/r40-views
node scratch/manju/tools/manju/check-layered-hair.mjs /private/r40 --fringe=observed40
node scratch/manju/tools/manju/check-face-sculpt.mjs /private/r33d --face-balanced --eye-sculpt
node scratch/manju/tools/manju/export-semantic-morph.mjs /private/r33d-portable --ear-retopo --face-balanced --eye-sculpt --layered-hair
node scratch/manju/tools/manju/export-semantic-morph.mjs /private/r40-portable --ear-retopo --layered-hair --fringe=observed40
STUDY_FRINGE=observed43 node scratch/manju/tools/manju/build-hair-calibrated.mjs
CHROMIUM_PATH=/path/to/chromium python scratch/manju/tools/manju/capture-hair-calibrated.py /private/hair.mp4 /private/hair-cameras/hair-cameras.json /private/r43-views
node scratch/manju/tools/manju/check-layered-hair.mjs /private/r43 --fringe=observed43
python scratch/manju/tools/manju/check-hair-crossings.py /private/r43/mesh-audit-input.json /private/r43/head-geometry.json base/qa/strict_crossing_gate.py /private/r43/crossings.json --check
python scratch/manju/tools/manju/check-posterior-contact.py /private/r32/mesh-audit-input.json /private/r43/head-geometry.json /private/r43/posterior-before.json
python scratch/manju/tools/manju/check-posterior-contact.py /private/r43/mesh-audit-input.json /private/r43/head-geometry.json /private/r43/posterior-after.json
python scratch/manju/tools/manju/check-hair-roots.py /private/r43/mesh-audit-input.json /private/r43/roots.json --check
node scratch/manju/tools/manju/export-semantic-morph.mjs /private/r43-portable --ear-retopo --face-balanced --eye-sculpt --layered-hair --fringe=observed43
node scratch/manju/tools/manju/build-morph-readback.mjs
CHROMIUM_PATH=/path/to/chromium python scratch/manju/tools/manju/capture-portable-hair.py /private/r43-portable/semantic-rig.glb /private/r43-turntable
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

## Garment-constrained hair (R44b, R45)

The full standard R43 turntable exposed a real back-shoulder fault.
Comparing the **same actual named physical clothing mesh arrays** at their
canonical coordinates, not image masks, gave 2385 existing R32 strict
contacts and 4461 for R43 (4189 new and 2113 removed). The role-specific
garment sampler uses actual rear triangle surface intersections from the
sailor bodice, sleeves, shoulder panels, back flap and other named main
cloth surfaces. It is intentionally not a universal clothing ontology.

R44b jointly constrains the posterior hair cross-sections to actual head
and clothing triangle surfaces, freezing real attached sections and their
neighbors. One rose-return solid developed two internal crossings when
compressed against the clothed area; R44b retains its original physical
path. It preserves the exact 165 original posterior head-contact tuples and
the exact 2385 original garment-contact tuples; no new contacts. This is
only regression prevention, not a collision-free claim.

R45 actively separates 14 actually contacted lower ribbons from the
posterior garment surface. The shift is along the fixed canonical
posterior axis for the **entire cross-section** with smooth station
transitions. Maximum shift .131H, no screen-space mask or transparency.
Actual strict rear shoulder/body hair-to-garment contacts: 2385→0; no
new pairs. This tested region is y−1.30..+.13 and depth z<.10 on actual
primary garment triangles, excluding trims, scalp, and coplanar/near
contact. It does not certify physics across an animated body. The new
hair has zero strict internal crossing on all 73 closed entities (60,544
actual triangles), 0 degenerate surfaces, neutral critical anterior
hair/skin pair count zero, exact prior 165 posterior head-contact
tuples preserved, 72/72 physical roots within .03H of another actual
surface. R45 actual observed dark-edge MAE on the same reliable source
side is 16.14→6.61px fit and 15.30→8.52px held, unchanged from R44b.
The four actual landmark tip errors remain 21.76→4.89px and
20.26→4.94px. It still does not reproduce the source eyelids, ear
cartilage, or individual bangs. A small pink hole in the upper rear dark
hair is a distinct inter-hair layering issue, not a garment penetration.

On the tested standard GLB, full 73 physical hair P/I, 16952 head
triangles, and all 13 actual clothing mesh position/index arrays match
the individual non-GLB audit arrays exactly, including the actual local
scarf TRS. The neutral full turntable and light expression clips are
ordinary GLTFLoader renders; no generator is needed in the viewer.
All five head expression samples used actual exported morph positions,
not regenerated reference meshes. The additional fixed-hair-vs-expression
front contact gate found R45 neutral/2 mouth poses zero but blinkHalf 60
and blinkNear 58 strict pairs. Thus R45 is a clothing-clearance checkpoint,
not a complete portable expression-safe assembly. Near-closed is not
entirely closed. A later candidate must constrain the fixed hair to the
union of actual facial expression surfaces before promotion.

```sh
node scratch/manju/tools/manju/check-layered-hair.mjs /private/r44b --fringe=observed44
node scratch/manju/tools/manju/check-layered-hair.mjs /private/r45 --fringe=observed45
python scratch/manju/tools/manju/check-hair-crossings.py /private/r45/mesh-audit-input.json /private/r45/head-geometry.json base/qa/strict_crossing_gate.py /private/r45/crossings.json --check
python scratch/manju/tools/manju/check-garment-contact.py /private/r32/mesh-audit-input.json /private/r45/garment-geometry.json /private/r45/cloth-before.json
python scratch/manju/tools/manju/check-garment-contact.py /private/r45/mesh-audit-input.json /private/r45/garment-geometry.json /private/r45/cloth-after.json --baseline /private/r45/cloth-before.json --check
node scratch/manju/tools/manju/export-semantic-morph.mjs /private/r45-portable --ear-retopo --face-balanced --eye-sculpt --layered-hair --fringe=observed45
python scratch/manju/tools/manju/check-observed-portable.py /private/r45-portable/semantic-rig.glb /private/r45 /private/r45/portable-exact.json
python scratch/manju/tools/manju/check-hair-front-poses.py /private/r45-portable/semantic-rig.glb /private/r45/mesh-audit-input.json /private/r45/front-poses.json # expected fail in blink
```

## Fixed hair against actual facial expression envelope (R47)

The R45 hair meets the rear apparel gate but cross-mesh front clearance
during actual blinks was not yet correct. Both independently decoded
head POSITION morph endpoint states and blink mixed weights revealed 60,
58, and 56 actual strict crossings, all on the **right long lock**. This
was not a static head self-crossing failure. No other strand is changed.
At asset construction time, the actual neutral and four expression skull
surface samplers define a fixed anatomical maximum forward envelope for
this one strand. The first .003H margin had residual six/four/six pairs
on two actual hair triangles. The final .012H margin clears these
without changing the connected eye/ear topology, garment or rear hair.
R47 compared to R45 changes only 144 positions of the right long lock,
maximum displacement .014355H; 72 other physical hair entities and all
physical triangle indices are exactly unchanged. Actual standard GLB
nine tested weight combinations (neutral, two eyelid endpoints, two
mouth endpoints, blink half/near mix, partial blink, mouth mix, combined
blink/mouth) have zero true hair-to-front-head strict pairs. The head
retains its previously validated real expressions; no camera or runtime
visibility switch was added. Actual prior posterior 165 contact tuples
are identically retained, specified garment region zero, 72/72 roots
contact, all 73 internal strict-zero. This remains finite sampled
position-morph verification, not proof for arbitrary weights, motion,
skinning, free hair simulation or coplanar contact.

```sh
node scratch/manju/tools/manju/check-layered-hair.mjs /private/r47 --fringe=observed47
node scratch/manju/tools/manju/export-semantic-morph.mjs /private/r47-portable --ear-retopo --face-balanced --eye-sculpt --layered-hair --fringe=observed47
python scratch/manju/tools/manju/check-observed-portable.py /private/r47-portable/semantic-rig.glb /private/r47 /private/r47/portable-exact.json
python scratch/manju/tools/manju/check-hair-front-poses.py /private/r47-portable/semantic-rig.glb /private/r47/mesh-audit-input.json /private/r47/front-poses.json
```

## Isolated pink root (R48)

After the R47 sampled-expression and garment checks, three actual rear
views (150°,180°,210°) showed one small isolated rose-colored opening in
the upper dark hair. This is not garment clipping. Physical render-part
IDs identify `rose central fine return` behind the intended root
coverage of `rear mantle lock 5` and `rear central plication`.
Real fixed-coordinate rear ray samples at the opening put the rose
surface .002–.008H behind (closer to the rear viewing ray than) the dark
hair coverage, with dark physical surface already present immediately
under it. Apply a single baked anatomical inward-depth field up to
.025H at the rose root and smoothly taper it to zero by y −.2H.
Do not resample the spline (which would shift unrelated distal vertices),
repaint a pixel, add an angle-specific patch, or hide the whole pink
part. The actual only changed physical strand has 350 vertices; 277
distal vertices are exact, all original indices and UVs preserved,
all 72 other hair entities unchanged. Exact real part-ID upper-rear
visible pixels for this strand drop 65/62/41→0 at the three test angles.
Its lower visible tip pixels remain exactly 3773/3963/3320 on the same
cameras. The unrelated outer black hair and lower pink tail remain
actual 3D surfaces. Back/side source video still lacks a precisely
registered opposite-face camera; these three angles are model-only
rotation inspection, not a source similarity score.

Neutral actual 73 closed pieces internal strict zero, anterior head
contact zero, original 165 exact posterior root contact tuples retained,
rear shoulder/body named-primary-garment strict zero, and all 72 roots
remain within .03H. Other intentionally layered hair surfaces are not a
global self-contact proof. No new pose/eye or garment parameters change.
The real standard GLB readback matches all 73 physical hair, 13 named
primary garment arrays and 16952 head triangles exactly; compared to
R47 binary, all 73 original hair indices, UVs and vertex colors are exact.
All nine sampled actual POSITION expression-weight hair/front-head
strict-contact tests remain zero. No geometry source, image, or video is
embedded in the repository.

```sh
node scratch/manju/tools/manju/check-layered-hair.mjs /private/r48 --fringe=observed48
node scratch/manju/tools/manju/export-semantic-morph.mjs /private/r48-portable --ear-retopo --face-balanced --eye-sculpt --layered-hair --fringe=observed48
python scratch/manju/tools/manju/check-observed-portable.py /private/r48-portable/semantic-rig.glb /private/r48 /private/r48/portable-exact.json
python scratch/manju/tools/manju/check-hair-front-poses.py /private/r48-portable/semantic-rig.glb /private/r48/mesh-audit-input.json /private/r48/front-poses.json
```

## Optional fixed ocular aperture candidate (R50)

Keep R48 as the prior, independently frozen full role. The R49 attempt
shrinking upper-lash ink alone was rejected: mean sampled visible dark
component thickness moved 11.71→9.58 px against 11.99 px reference
(fitted); held camera thickness 11.84→9.75 against 11.80. Actual images
introduced a weaker eyelid than the reference. The R50 candidate
restores most authored lash thickness, raises the brow surface .042H
along actual skin, and transforms the same physical surrounding eye
mesh and existing attached sclera/iris/lid in fixed anatomical space.
Peripheral horizontal compression is .155 times the distance from the
eye center with a guarded central zone (preserves most iris width);
vertical and depth tangent slopes .15 and .16, smoothly supported by
the ocular neighborhood. The eye does not rotate toward the camera.
No vertex is added, removed or reindexed. Source and model keep the
same rigid camera calibration; true far-eye occlusion is a result of
the one fixed geometric shape, not a visibility rule.

22 fitted reference frames / 15 angular bins and 10 separately held
view frames / 8 bins have new actual renders. The diagnostic local
color aperture measure uses 16 fitted observations and 6 held (some
frontal images contain two measured eyes). It is not a semantic pixel
segmentation truth. Near-eye aperture width MAE decreases 14.31→7.31
px fitted, 13.67→9.83 held; extent/area MAE 161→106.6, 164.5→127.2 px.
Far red-iris width MAE across 7 reliable oblique fitted frames
4.14→.71 px, across two held 4.5→.5 px. In the fitted frames, the two
source frames without a visible detectable far iris now also do not
show one, rather than always showing both as in R48. In exchange,
near iris width MAE grows 1.19→2.56 fitted / 1.67→2.5 held, and full
visible skin contour error increases 1.796→1.828% H and
1.774→1.788% H. New upper ink thickness is 11.52/11.80 px;
source 11.99/11.80. Fitting and held views are subsets of the same
AI-generated source video and are repeatedly inspected for milestone
comparison; they are not a fresh independent statistical test.
No credible bare reference exists for +15..70°; arbitrary model
turntable angles are not scored as recovered ground-truth cameras.
This remains an optional local candidate with known whole-face
residuals and uncorrected ear/pinna, brow and hair appearance.

Actual standard glTF asset contains the identical 16952-triangle head
index, four POSITION morph targets on 28 meshes and two real clips.
At neutral the 73 original R48 fixed hair solid positions/indices and
all 13 primary garment surface arrays remain exactly identical. The
full exported head's nine sampled morph combinations each have zero
strict internal triangle pairs; all nine have zero sampled
hair/critical-anterior-head strict pairs. All 165 prior exact
posterior contact tuples remain, and hair and garment arrays are
unchanged from their previously verified static crossing scope.
An arbitrary blend, skeletal motion, free cloth/hair and coplanar
contact remain outside these gates. Actual standard-GLTFLoader
renders verify the partially closed, near-closed and open mouth
shapes; not complete eyelid sealing.

```sh
node scratch/manju/tools/manju/check-eye-aperture.mjs
node scratch/manju/tools/manju/build-calibrated.mjs
python scratch/manju/tools/manju/capture-face-calibrated.py /private/bare.mp4 /private/dense-cameras.json /private/r50-views --baseline semantic-face-sculpt-balanced-eye-retopo-fork --candidate semantic-face-sculpt-balanced-eye-aperture-ink-retopo-fork
python scratch/manju/tools/manju/measure-eye-render-region.py /private/bare.mp4 /private/dense-cameras.json /private/r50-views /private/r50-views/eye-region-report.json --before semantic-face-sculpt-balanced-eye-retopo-fork --after semantic-face-sculpt-balanced-eye-aperture-ink-retopo-fork
node scratch/manju/tools/manju/check-layered-hair.mjs /private/r50-audit --fringe=observed48 --eye-aperture --eye-ink
node scratch/manju/tools/manju/export-semantic-morph.mjs /private/r50-portable --ear-retopo --face-balanced --eye-sculpt --eye-aperture --eye-ink --layered-hair --fringe=observed48
python scratch/manju/tools/manju/check-observed-portable.py /private/r50-portable/semantic-rig.glb /private/r50-audit /private/r50-audit/portable-exact.json
python scratch/manju/tools/manju/check-hair-front-poses.py /private/r50-portable/semantic-rig.glb /private/r50-audit/mesh-audit-input.json /private/r50-audit/front-poses.json
STUDY_FRINGE=observed48 STUDY_INK=1 STUDY_APERTURE=1 node scratch/manju/tools/manju/build-hair-calibrated.mjs
python scratch/manju/tools/manju/capture-hair-calibrated.py /private/hair.mp4 /private/hair-cameras.json /private/r50-hair-views
python scratch/manju/tools/manju/capture-morph-readback.py /private/r50-portable/semantic-rig.glb /private/r50-morph-views
```

## Independent central forelock separation study (R51–R55)

Reliable original hair-reference views show a narrow left forelock tip
separate from the principal central sweep. The previous construction
had those two physical tips nearly coincident, producing a single
large silhouette. R51 uses four manually estimated visible tip
observations (frames 0,36,42,60; frame 60 less certain near the lash)
and two held visible ones (18,216). At three very lateral views the
two tips overlap or identity is ambiguous; no coordinates are
invented. Fixed pose/camera least-squares gives distal offset
[-.04895113,.00500550,.02467317] H. The actual swept vertices yield
approximately 16.73→3.70 px tip reprojection error fitted and
20.95→6.88 px held. The original root and the four other previously
measured tips are unchanged. This is actual projected *mesh endpoint*
comparison against uncertain clicks, not recovered full-truth
geometry or proof the limit is reached.

R51 narrows and shifts the independent thin blade, improving physical
separation but exposing too much forehead. R52 widens only the
inside middle rail of the principal sweep. R53 widens the neighboring
splayed far fringe's inner rail, retaking most coverage while
preserving measured tips. R53 introduces actual 76 strictly crossing
pairs with the slim returning fork, so it is not the selected asset.
R54 attempts a guide-level depth shift but arc-length resweeping
moves distal vertices and worsens another pair from 266→284.
R55 instead keeps R53's guide and applies a compact supported depth
field directly to the actual splayed-strand positions (y .58–.85 H,
x<.20 H). Exactly 100/446 R53 vertices shift, maximum .027H;
all 203 protected distal or outer positions are bit-identical, and
every original physical index remains. No camera-dependent shape,
line overlay or visibility gate is used. All 70 unrelated hair
solid arrays and the complete R50 head/garment surface arrays remain
unchanged.

Actual physical triangle checks use the shared strict noncoplanar
predicate. Three changed closed pieces each have zero internal
crossings. The three changed pieces versus their neighbor layers in
the declared anterior ROI (y .35–.65H, any z>.32H, any |x|<.32H)
reduce actual strict triangle pairs 294→166. Full named strand pairs:
principal sweep / central thin blade 312→186, slim returning fork /
splayed far fringe 0→0 (intermediate R53 76), splayed far fringe /
last right narrow wisp 266→266. The intentionally embedded inner
crown overlap 2 / splayed far fringe full count 162→170; its
visible ROI count remains 37. These nonzero overlaps are disclosed,
not asserted collision-free. We do not claim arbitrary layer or
dynamic hair/cloth separation. The source forehead's visible-skin
area is still substantially different: R50 area MAE 1703.5px fit /
1644 held, R51 2322.2/2243, R52 2029.3/1989.7, R53 1739/1682.7,
R54 1912.8/1862.3, R55 1782/1742. The weak color-mask overlap IoU
also slightly regresses from R50 .1491/.1405 to R55 .1458/.1377.
Thus this stage is a local split-tip and geometrical-layer
improvement, not evidence of complete frontal or global art
matching; it remains a reversible role candidate. Especially the
source's more coherent thin temple arc and the visible ear fold
remain uncorrected.

```sh
STUDY_FRINGE=observed55 STUDY_INK=1 STUDY_APERTURE=1 node scratch/manju/tools/manju/build-hair-calibrated.mjs
python scratch/manju/tools/manju/capture-hair-calibrated.py /private/hair.mp4 /private/hair-cameras.json /private/r55-views
python scratch/manju/tools/manju/fit-fringe-tips.py /private/hair-cameras.json /private/r50-views/actual-guide-endpoints.json /private/r55-views/tip-fit.json --after /private/r55-views/actual-guide-endpoints.json
node scratch/manju/tools/manju/check-layered-hair.mjs /private/r55-audit --fringe=observed55 --eye-aperture --eye-ink
python scratch/manju/tools/manju/check-fringe-contacts.py /private/r50-audit/mesh-audit-input.json /private/r55-audit/mesh-audit-input.json /private/r55-audit/front-lock-contact.json --check
node scratch/manju/tools/manju/export-semantic-morph.mjs /private/r55-portable --ear-retopo --face-balanced --eye-sculpt --eye-aperture --eye-ink --layered-hair --fringe=observed55
python scratch/manju/tools/manju/check-observed-portable.py /private/r55-portable/semantic-rig.glb /private/r55-audit /private/r55-audit/portable-exact.json
python scratch/manju/tools/manju/check-hair-front-poses.py /private/r55-portable/semantic-rig.glb /private/r55-audit/mesh-audit-input.json /private/r55-audit/front-poses.json
```

R55 actual standard GLB readback matches 73 physical hair, 13 primary
garments and all 16952 fixed head triangles; 28 mesh morph target
sets with four deltas and the same two standard animation clips.
The head and garment audited JSON are byte-identical to R50.
Each of the nine sampled exported POSITION combinations remains
strict-zero in the declared front-head/hair region. Actual
standard-loader rendering independently reviews eye closure against
the new fringe. The role-specific source candidate is stored without
embedding third-party image or video references.

## Compact true central fringe section thinning (R56–R57)

The strong-side original frontal fringe is less forward of the forehead
than the current role, and the central two pieces read too thick.
Using each existing physical sweep's transported section normal,
reduce only the normal-axis radius, not its lateral axis, and translate
the middle arc .020H toward the head. R56 applied the field more widely;
R57 tapers it to zero above .76H for a less invasive upper crown.
At the measured mid/lower station band (center y .53–.63H), the new
normal thickness is .550/.544 of the original two pieces, measured by
actual section covariance; lateral dimensions keep ratio 1.00. Only
204 / 216 vertices move (maximum .02542/.02544H), both root and tip
positions remain bitwise identical, all indices retained, and the
remaining 71 solid hair arrays are unchanged. Positional editing uses
the actual same true sweep's frame, not a camera-dependent width.
No change to the previous R50 head, wardrobe or morph definitions.

True local physical pair counts improve R55→R57: anterior region
166→133; principal/central pair 37→4 in ROI, full 186→156. Both
modified solid self counts remain zero; all declared other full
strand pair counts unchanged (0,266), and inner underlayer full 170
and visible 37 unchanged. These are still nonzero layer overlaps.
R57 same source-side 54 row observations (3 fitted cameras between
49°–95°, actual dark boundary) improve 9.80→8.41 px MAE and 18 rows
(1 separately held camera) 13.33→12.44. The weak nine-camera
forehead patch's visible-skin area MAE improves 1782→1727 fitted,
1742→1694 held, but remains slightly worse than R50 (1703.5/1644).
An existing thin temple slit at 82° has the identical 52 classified
skin pixels in the same ROI for R55, R56 and R57; earlier visual
suspicion of a new defect was incorrect. The source does not show
the slit and the broad ear-overlying hair and ear inner shape are
still visibly different. Store as a local, verifiable candidate,
not global aesthetic completion.

```sh
node scratch/manju/tools/manju/check-layered-hair.mjs /private/r57-audit --fringe=observed57 --eye-aperture --eye-ink
python scratch/manju/tools/manju/check-fringe-contacts.py /private/r55-audit/mesh-audit-input.json /private/r57-audit/mesh-audit-input.json /private/r57-audit/front-lock-contact.json --check
STUDY_FRINGE=observed57 STUDY_INK=1 STUDY_APERTURE=1 node scratch/manju/tools/manju/build-hair-calibrated.mjs
python scratch/manju/tools/manju/capture-hair-calibrated.py /private/hair.mp4 /private/hair-cameras.json /private/r57-views
python scratch/manju/tools/manju/measure-fringe-front-edge.py /private/hair-cameras.json /private/r55-views /private/r57-views /private/r57-views/front-edge-report.json
node scratch/manju/tools/manju/export-semantic-morph.mjs /private/r57-portable --ear-retopo --face-balanced --eye-sculpt --eye-aperture --eye-ink --layered-hair --fringe=observed57
python scratch/manju/tools/manju/check-observed-portable.py /private/r57-portable/semantic-rig.glb /private/r57-audit /private/r57-audit/portable-exact.json
python scratch/manju/tools/manju/check-hair-front-poses.py /private/r57-portable/semantic-rig.glb /private/r57-audit/mesh-audit-input.json /private/r57-audit/front-poses.json
```

## Connected ear-lobe and actual ear surface ink candidate (R58–R61b)

Retain the R57 physical hair and wardrobe. The old retained connected
ear retopology has correct topology but visually pale pinna/short
lobule and incomplete visible contours. A fixed local role edit
applies mean semantic ring weights to actual vertex/edge/face labels.
The outer patch boundary ring zero is exactly preserved. R58 moves
the lower ring region y −.032H / |x| +.016H and slightly toward the
nose. It extends the ear but increases projected oblique/rear face
contours; reject it as an overall shape. R59 adds actual physical
surface-attached outer, inner and fork marks separately on that
shape. R60 uses y −.028H / |x| −.006H instead. R61 targets the existing
outer rim by weights [0,.65,1,.55,.20], y −.024H, |x| −.010H,
z +.004H with compact lower-pin­na support. The actual old R50/R57
head neutral changes 594 vertices above 1e−7 H (max .02463H);
all 16952 original triangle indices preserved, ranges |x| .291–.423,
y .208–.300, z −.084–+.095. No other head shape, face or clothing
parameter is changed. The actual outer/interior fold mesh is still
the underlying connected true geometry, not a painted paper ear.

R61 physically darkens and follows the existing three ring/fork
anatomical paths; R61b replaces only the outer line's interpolated
side-projected path with an ordered connected semantically labeled
ring and its actual subdivided edges, offset along true normals.
This is a real 3D tube on an explicit edge path, never a screen
overlay or camera visibility rule. A side-projection gap near the
ear's overhung lobule is **not a nearest-surface distance**: original
R61 showed apparent .058H side projection separation but actual
nearest triangle distances were .00299/.00308H, zero samples >.006.
Correct interpretation is a projection limitation, not an actual
.058H floating stroke. New R61b topology path centroids have true
nearest triangle maximum .002H, the three other surface-attached
lines each <=.00249H. Their existing physical head geometry and
interior marks remain exactly the same. The outer line appears more
continuous in the actual side source-camera comparison.

Four manually fixed reliable side-camera ear ROIs are compared using
a weak visible contrasting-pixel diagnostic. Source counts
317/324/338/332, previously retained R50 counts 131/128/128/101,
R61 234/228/163/150, R61b 256/238/177/150. At frames 86 and 94 the
bottom contrasting mark extends from 230/231 to 239/240 crop pixels;
the source reaches 242/247. The other side still has much smaller
and differently positioned ears/poor concha resemblance. R61b
actual full visible skin-edge fit/held error is 1.851% / 1.811% H vs
R50 1.828% / 1.788% H. R58 was worse at 1.890% / 1.833%, R60
1.853% / 1.809%; the remaining small outline regression is mainly
rear/oblique ear shape. Only ink changes R61→R61b; the weak whole
skin-mask metric also changes slightly due dark lines. Do not report
this as a completed ear anatomical or global art match.

Exact ordinary glTF R61→R61b accessor comparison: 240 named meshes;
only 2 outer ear-line POSITION and NORMAL arrays differ. All indices,
all morph deltas, 73 hair, 13 garment, the 16952 true head triangles
and all 28 real morph sets/2 actual standard clips remain identical
between those two assets. Relative to R57 the actual frozen
73 hair and 13 primary garment arrays are unchanged; 165 old
posterior contact tuples exactly match. R61 complete head in the
nine sampled POSITION combinations all strict-zero, inherited by
R61b exact actual position/morph identity. R61b independently reruns
nine frontal-hair/actual-head strict-zero. The role remains fixed
anatomical geometry with a finite tested morph scope, not general
dynamic collision proof.

```sh
node scratch/manju/tools/manju/check-ear-detail.mjs
node scratch/manju/tools/manju/build-calibrated.mjs
python scratch/manju/tools/manju/capture-face-calibrated.py /private/bare.mp4 /private/dense-cameras.json /private/r61b-views --baseline semantic-face-sculpt-balanced-eye-aperture-ink-earlobe-ear-rim-earink-retopo-fork --candidate semantic-face-sculpt-balanced-eye-aperture-ink-earlobe-ear-rim-earink-ear-topology-retopo-fork
python scratch/manju/tools/manju/measure-ear-ink.py /private/ear-reference-crops /private/r61b-views /private/r61b-views/ear-ink-region.json --before semantic-face-sculpt-balanced-eye-aperture-ink-earlobe-ear-rim-earink-retopo-fork --after semantic-face-sculpt-balanced-eye-aperture-ink-earlobe-ear-rim-earink-ear-topology-retopo-fork
node scratch/manju/tools/manju/check-layered-hair.mjs /private/r61b-audit --fringe=observed57 --eye-aperture --eye-ink --ear-lobe=rim --ear-ink-topology
node scratch/manju/tools/manju/export-semantic-morph.mjs /private/r61b-portable --ear-retopo --face-balanced --eye-sculpt --eye-aperture --eye-ink --ear-lobe=rim --ear-ink-topology --layered-hair --fringe=observed57
python scratch/manju/tools/manju/check-observed-portable.py /private/r61b-portable/semantic-rig.glb /private/r61b-audit /private/r61b-audit/portable-exact.json
python scratch/manju/tools/manju/check-hair-front-poses.py /private/r61b-portable/semantic-rig.glb /private/r61b-audit/mesh-audit-input.json /private/r61b-audit/front-poses.json
STUDY_FRINGE=observed57 STUDY_INK=1 STUDY_APERTURE=1 STUDY_EAR=rim STUDY_EAR_INK=topology node scratch/manju/tools/manju/build-hair-calibrated.mjs
python scratch/manju/tools/manju/capture-hair-calibrated.py /private/hair.mp4 /private/hair-cameras.json /private/r61b-dressed-views
```

## Wider dark outer side curtain, anatomical ear clearance (R65)

The calibrated source shows dark hair extending forward behind the near ear, not the large exposed pink panel of the prior mesh. Four reliable fitted cameras and two held-out same-side cameras show the same difference; the unobserved side is not claimed as source truth. R62 (two short temple rim sections narrowed) changed very little visually. The rejected R63 widened the existing two outer rear locks and visibly restored dark coverage, but introduced 206 new full-head/ear triangle crossings. R64 constrained each section against the actual lateral head surface, restored zero strict head/ear intersections, but increased total layer contacts and partly obscured the ear. R65 retains this genuinely anatomical axis projection, contours a smooth ear-height notch, and thins the **inside** face of each swept side curtain rather than adding an external painted panel. There is no camera variable in its geometry. The unchanged original roots, endcaps, outer surface extrema for the thickness pass, indices and UV topology remain usable.

Actual audit: the two 446-vertex / 888-triangle ribbons `rear mantle lock 0` and `rear mantle lock 9` each change 276 position rows; their first and last rings, root/tip caps, the other 71 physical hair meshes, head and actual garment geometry are identical to the preceding frozen model. No true strict crossing within either changed ribbon or between it and the complete head or 13 primary garments. The full-head posterior named ROI retains the exact prior 165 intentional contact tuples; the previously zero static primary back-body garment test stays zero. All cross pairs involving either edited ribbon (other physical layers) decrease 3812→3108; the defined side subregion decreases 2517→1813. The exact pair table still records increases between certain crown, mantle and shoulder-flip strands: this is not a global inter-layer clearance or dynamic cloth proof.

The actual calibrated dark outer rear boundary has full measured row coverage (44 fitted, 22 held-out; no omitted rows), mean absolute pixel boundary gap 66.386→42.045 and 66.136→44.545 respectively within the 520-square cropped rendering. This is a local silhouette diagnostic, not a whole-face quality score. The remaining side curtain contour and pink interior still differ; the near ear is partly occluded in the side view and its shape/position is not a finished likeness. The previous R63/64 intermediate directions are not offered as final model choices.

Reproduce the existing frozen R61b baseline and selected candidate, without including external reference files in version control:

```sh
node scratch/manju/tools/manju/check-layered-hair.mjs /private/r61b-audit --fringe=observed57 --eye-aperture --eye-ink --ear-lobe=rim --ear-ink-topology
node scratch/manju/tools/manju/check-layered-hair.mjs /private/r65-audit --fringe=observed65 --eye-aperture --eye-ink --ear-lobe=rim --ear-ink-topology
python scratch/manju/tools/manju/check-side-curtain-contacts.py /private/r61b-audit /private/r65-audit --check
python scratch/manju/tools/manju/check-posterior-contact.py /private/r65-audit/mesh-audit-input.json /private/r65-audit/head-geometry.json /private/r65-audit/posterior-after.json
python scratch/manju/tools/manju/check-garment-contact.py /private/r65-audit/mesh-audit-input.json /private/r65-audit/garment-geometry.json /private/r65-audit/cloth.json
node scratch/manju/tools/manju/export-semantic-morph.mjs /private/r65-portable --ear-retopo --face-balanced --eye-sculpt --eye-aperture --eye-ink --ear-lobe=rim --ear-ink-topology --layered-hair --fringe=observed65
python scratch/manju/tools/manju/check-observed-portable.py /private/r65-portable/semantic-rig.glb /private/r65-audit /private/r65-audit/portable-exact.json
python scratch/manju/tools/manju/check-hair-front-poses.py /private/r65-portable/semantic-rig.glb /private/r65-audit/mesh-audit-input.json /private/r65-audit/front-poses.json
STUDY_FRINGE=observed65 STUDY_INK=1 STUDY_APERTURE=1 STUDY_EAR=rim STUDY_EAR_INK=topology node scratch/manju/tools/manju/build-hair-calibrated.mjs
python scratch/manju/tools/manju/capture-hair-calibrated.py /private/hair.mp4 /private/hair-cameras.json /private/r65-view
python scratch/manju/tools/manju/measure-side-curtain.py /private/hair-cameras.json /private/r61b-view /private/r65-view /private/r65-view/side-edge.json
```

Actual standard GLB 8,372,484 bytes, SHA-256 `ea551a332f98d116d04aebb47c8b78bc527fbfb134d8afdf5fba9e11ede60432`. Full binary accessors: 1191 total, 1183 identical to R61b; the eight differences are POSITION/NORMAL for the two changed physical ribbons and their two derived fixed outlines. All actual topology, UV, color, face morphs and transforms are unchanged. Stock loader verifies all 73 physical and 92 detail meshes and 28 driven mesh targets in two clips. The actual exported 73/13/16952 audit arrays match exactly; nine declared expression combinations with the fixed hair all have zero strict anterior face/physical-hair crossings.

## Front sweep joined via a separate recessed ribbon (R67)

Actual reliable frontal and same-side oblique source pictures show the dark main sweep continuous across the forehead, with fine separate tapered ends. R65 had an obvious skin-colored central diamond and a blocky distal right fringe, even though its side curtain improved. R66 filled that central gap by broadening the returning fork, sculpted the outer edge of the splayed strand, and arced upward the last wisp (the latter is not separately identifiable in the reference; it is a conservative artistic adjustment). The two individually measured central fork/splay tips and the principal sweep remain exactly in place. R66 visibly improved all nine calibrated hair angles but introduced 58 crossings of the true principal sweep and returning fork and raised local fringe crossings 764→848, hence was not selected.

R67 recesses the newly extended inner rail only in x-near-zero / y .54–.80 H, preserving the fixed root and tip. It separates the true fork behind the principal lock rather than drawing a line over a merged face, while thinning the inner radial surface of the raised wisp, preserving its actual outward extreme. The three named 446V/888tri physical meshes change 220, 176 and 297 XYZ rows respectively; all root rings/caps, both previously observed tip rings/caps, indices and UVs remain fixed, as do all other 70 physical hair meshes, actual connected head and primary garments. The last wisp’s distal ring/cap follows its deliberate tip elevation; its root ring/cap remains fixed. Three actual changed meshes have no internal strict crossing or strict penetration of the full head/13 primary garments. Full selected cross-mesh pairs decrease 2446→2306; the declared visible anterior ROI decreases 764→620. The principal/fork pairing stays zero (R66's 58 removed), central thin/fork full 120→84, anterior 44→2. Other pair changes, including crown overlap increases, remain explicitly in the report; these are still overlapping independent hair solids, not a global clearance or dynamic simulation proof. The previously frozen posterior 165 contact tuples are identical, and no edited component enters the static back-garment issue.

Verified fixed camera actual dark-pixel mask in the stated x100..419/y175..294 crop: total mismatch over six fit frames 29209→26902 pixels, independent three held-out frames 14274→13148; each of the nine actual observed same-side angles improves. This imperfect mask also includes some eyebrow/lash shadows and is not a whole-face resemblance score. The central gap is visibly reduced, but main sweep still too broad and side/ear/cheek likeness, longer fine tips, and the source highlight rhythm remain unfinished. No opposite source is inferred.

### Actual renderer geometry provenance

A stale HTML build was detected during development because the previous preview bundle was generated before the new variant source. That image is deliberately excluded. The role capture now reads a fresh standard WebGL scene's **actual** connected head and 73 named physical hair mesh Float32 XYZ and Uint32 triangle index bytes in deterministic little-endian order. For each named mesh stream: 12-byte little-endian header (UTF-8 name byte count, flattened position count, flattened index count), actual UTF-8 name, Float32 little-endian XYZ and Uint32 little-endian indices. A browser-side SHA-256 of all streams is compared with independently derived expected bytes from the audit JSON using Python, and the requested variant is checked, before decoding video or creating any rendered pictures. HTML SHA and actual active config are recorded as well. R67 positive 74 meshes / 1,400,619 B / SHA-256 `e902ee9309ac90a66f58fb4b39362bbdc477de27b1bf20dedcea8c2e1b1661c7`. A genuine negative using R67 browser and R65 expected audit (`745a58a01997ce5d625e6975fa29039c9777a9246c5f71f39708ee9f891dccc3`) raises an error before video is decoded, zero PNGs. This digest covers neutral physical XYZ and topology, not material, decorations, arbitrary posed positions or animation pixels.

Actual standard R67 asset 8,372,488 B, SHA-256 `2f5d58738b30a41b2e5fd26c0d7b7958af1f2978552e7318940afc063dccdaf4`. Ordinary GLTFLoader reads all 73 physical/92 detail meshes, 28 genuine morph-driven components and two animations exactly. Of 1191 binary accessors, 26 change (only the three edited physical hair streams and their eight material/ink/outline details), 1165 remain byte-identical; the tiny fixed pigment changes derive from changed anatomical height. All shape deltas, indices, UV and transforms are identical. Full actual 73/13/16952 audit arrays match; nine sampled expression combinations have zero strict anterior head/physical-hair triangle crossings.

Reproduce without checking private source imagery into Git:

```sh
node scratch/manju/tools/manju/check-layered-hair.mjs /private/r65-audit --fringe=observed65 --eye-aperture --eye-ink --ear-lobe=rim --ear-ink-topology
node scratch/manju/tools/manju/check-layered-hair.mjs /private/r67-audit --fringe=observed67 --eye-aperture --eye-ink --ear-lobe=rim --ear-ink-topology
python scratch/manju/tools/manju/check-fringe-form-contacts.py /private/r65-audit /private/r67-audit --check
node scratch/manju/tools/manju/export-semantic-morph.mjs /private/r67-portable --ear-retopo --face-balanced --eye-sculpt --eye-aperture --eye-ink --ear-lobe=rim --ear-ink-topology --layered-hair --fringe=observed67
python scratch/manju/tools/manju/check-observed-portable.py /private/r67-portable/semantic-rig.glb /private/r67-audit /private/r67-portable/portable-exact.json
python scratch/manju/tools/manju/check-hair-front-poses.py /private/r67-portable/semantic-rig.glb /private/r67-audit/mesh-audit-input.json /private/r67-portable/front-poses.json
STUDY_FRINGE=observed67 STUDY_INK=1 STUDY_APERTURE=1 STUDY_EAR=rim STUDY_EAR_INK=topology node scratch/manju/tools/manju/build-hair-calibrated.mjs
python scratch/manju/tools/manju/capture-hair-calibrated.py /private/hair.mp4 /private/hair-cameras.json /private/r67-view --expected-audit /private/r67-audit --variant observed67
python scratch/manju/tools/manju/measure-fringe-form.py /private/hair-cameras.json /private/r65-view /private/r67-view
```

## Shared real eye opening and attached iris/liner profile (R70)

The source eye has a pronounced straighter upper margin and comparatively narrower white aperture. Its visible near iris is still large; simply making the lids look half-closed is wrong. R68 tested extra exterior compression and a slight height restoration in a fixed anatomy field. Although held-out aperture width improved, the upper eyeliner became too short, and fit errors were mixed. R69 changed the real orbital profile (upper height .012, lower .086), obtaining the flatter lid and less prematurely visible distant iris, but clipped too much of the near iris and produced two strict mirror-symmetric inner eyelid crossings at the actual near-blink pose. Both are rejected intermediate candidates.

R70 introduces a role-owned `manjuEyeProfile` as one explicit shared identity for the **actual connected orbital rings, closed physical sclera, curved inscribed red pigment and attached upper/lower lid/wing geometry**. The selected optional faceted shape uses upper .021 H, lower .084 H, wing reach .032 H and spike reach .007 H; the neutral aperture remains coherent with the existing physical eyelid collision solve and fixed geometry. The posed collision cache is keyed by this actual profile. It never chooses a shape based on camera angle. The role's prior default profile remains identical to the frozen predecessor. Selected stronger physical upper ink is anchored to existing skin, and the fixed eye field retains the previously verified true ocular deformation with modest exterior width compression and vertical release.

All 73 actual hair physical arrays and all 13 primary garment pieces and head indices are unchanged from R67. The neutral head changes 1206 real position rows above tolerance, max .01758 H; support x ±.369, y .200–.474, z ≥.07066. Both actual closed eye solids have 1226 vertices/2448 triangles, zero boundary/nonmanifold/misoriented edges and zero strict intrinsic crossing. New ordinary asset SHA-256 `44f0b0c1520c901c8e9538e92674fc6f3883dc42aaa1b4696ae46dbe8be34c3f` 8,372,648 B, exact repeat export after removing the failed alternative configuration. Source readback matches all 73 physical and 92 detail meshes, 16952 actual head triangles, 13 garment members, four true shape keys on 28 objects and two animations. Actual full head nine sampled pose tests all zero strict self crossings (including previously failed near-blink), and all nine actual anterior hair/head tests also zero. All prior posterior 165 exact contact tuples and the unchanged zero static primary garment scope are retained. No absolute global collision-free or full cloth dynamics claim follows.

Frozen same-camera eye diagnostics: 16 fitted near-eye observations, 6 held-out. Fitted aperture height error 4.25→2.75 px, upper ink area error 64.875→54.56 and thickness 1.035→.60; held-out width 12.83→10.17, height 8.33→7.33, upper width 6.67→4.83, area 54.83→49.50, thickness 1.23→.79. Far-iris red-pixel error 32→19.43 fit and 63→34.5 held; near-iris heights almost unchanged and red pixel area recovers much of the failed R69 (R70 actual near mean 525.94/527.67 vs original source 545.125/542.17). Fitted near-red area MAE increases 31.94→40.31, fitted width MAE 7.31→7.75, and fitted aperture-area MAE 106.56→132.69. Full measured face skin-edge mean is slightly worse 1.851→1.865% H fit and 1.811→1.825% H held. These imperfect pixel criteria and actual near-eye comparisons support a localized eye/upper-lid stylistic improvement, not an overall likeness. Overall jaw, cheek/nape and ear silhouette remain unfinished.

The calibrated hair capture verifies the actual 74 neutral physical meshes against the independent audit; selected R70 geometry digest `49763c4085ab64b2060038e994e8e922b1e3678db35459404f7139a0e539f696`. The naked-head capture adds identical preflight for each actual neutral head before any camera is rendered. Frozen R67 head digest `a9707a2ec0fcee52387060df3d1537320991a42fe22dedad8b278af93c2ba0f6` versus selected R70 `e591ee683344cfce3767b1edd42cbf14ec21d0c6d123af20361dca26a0acaa29`, each 306,664 bytes; both matched independent JSON and wrong old expected head with actual new browser was rejected, no PNGs. As before, this receipt is neutral physical XYZ/index provenance, not a guarantee for material or animation.

Reproduce with the private existing source reference and calibration only (no external media in source repo):

```sh
node scratch/manju/tools/manju/check-layered-hair.mjs /private/r70-audit --fringe=observed67 --eye-faceted --eye-ink --ear-lobe=rim --ear-ink-topology
node scratch/manju/tools/manju/export-semantic-morph.mjs /private/r70-portable --ear-retopo --face-balanced --eye-sculpt --eye-faceted --eye-ink --ear-lobe=rim --ear-ink-topology --layered-hair --fringe=observed67
python scratch/manju/tools/manju/check-observed-portable.py /private/r70-portable/semantic-rig.glb /private/r70-audit /private/r70-audit/portable-exact.json
python scratch/manju/tools/manju/check-hair-front-poses.py /private/r70-portable/semantic-rig.glb /private/r70-audit/mesh-audit-input.json /private/r70-portable/front-poses.json
node scratch/manju/tools/manju/build-calibrated.mjs
python scratch/manju/tools/manju/capture-face-calibrated.py /private/bare.mp4 /private/dense-cameras.json /private/r70-view --baseline semantic-face-sculpt-balanced-eye-aperture-ink-earlobe-ear-rim-earink-ear-topology-retopo-fork --candidate semantic-face-sculpt-balanced-eye-faceted-aperture-ink-earlobe-ear-rim-earink-ear-topology-retopo-fork --baseline-audit /private/r67-audit --candidate-audit /private/r70-audit
python scratch/manju/tools/manju/measure-eye-render-region.py /private/bare.mp4 /private/dense-cameras.json /private/r70-view /private/r70-view/eye-region-report.json --before semantic-face-sculpt-balanced-eye-aperture-ink-earlobe-ear-rim-earink-ear-topology-retopo-fork --after semantic-face-sculpt-balanced-eye-faceted-aperture-ink-earlobe-ear-rim-earink-ear-topology-retopo-fork
STUDY_FRINGE=observed67 STUDY_INK=1 STUDY_APERTURE=1 STUDY_FACETED=1 STUDY_EAR=rim STUDY_EAR_INK=topology node scratch/manju/tools/manju/build-hair-calibrated.mjs
python scratch/manju/tools/manju/capture-hair-calibrated.py /private/hair.mp4 /private/hair-cameras.json /private/r70-dressed --expected-audit /private/r70-audit --variant observed67
```

Independent ordinary asset check: 1191 attribute keys, 226 changed only on actual eyes, cheek marks, connected head and head outer outline; other 965 including **all** physical hair attributes unchanged. Each closed eye's positive signed geometric volume remains about .000779 H³ (prior .000807 H³; −3.44% rather than collapse), the ordinary actual near blink and combined blink-mouth poses independently pass full head and anterior hair strict gates, and the actual posterior ROI contains no changed head faces. Independent 15 standard render poses and 32 source camera views support the bounded ocular milestone; the near iris is still rounder/larger and dark line thicker than desired in some angles.

The role-specific receipt byte encoder is now replaced by the canonical byte-identical Animaker main shared v1 modules (`d4f192e83d7f6b9ae3bd5bd17bebf45501b78f87`). The remaining role adapter only supplies the ordered actual geometries. Ordinary cloud browser verification re-read the frozen R67 bare digest a9707a2e…, R70 bare e591ee68…, and R70 dressed 49763c40… through the shared JS and independently generated Python receipts, retaining the exact previous lengths and digests. All three wrong-expected mismatches were rejected, no rendered images produced by this probe. This is neutral local indexed geometry provenance only; the shared contract includes no material, camera, pose, or source-reference format inference.

## Measured fixed lower side cheek and pinna width (R71)

The earlier ocular refinement left a broad lower side cheek / ear junction in some registered bare views. This is not a request to shrink the doll-like whole head. The source still has non-negligible temporal pose/identity inconsistency and no trustworthy opposing middle-angle coverage in the original bare sweep. R71 uses the actual accepted R70 semantic head and its original cameras/rigid common pose, not an independently de-rolled or retouched image.

A bounded symmetric anatomical xyz field narrows the side-cheek and outer pinna support in x only. A ten-amplitude source contour scan on accepted near frontal and observed oblique views (|yaw| ≤76°, original source image rows 490–550) chooses .032 H from the twelve fit observations; the four held-out views are reported without selecting the parameter on them. The same fixed field is applied to the actual connected skin + fixed anchors; a smooth zero zone protects all actual eye rings and the mouth region, and the ordered real ocular meshes are explicitly protected. The field uses no camera or per-view image. Its strongest support is the side cheek/physical ear, not the central jaw/chin.

Projected-cage fit-only mean width-boundary residual 2.264→1.581% H, held-out 2.493→1.559% H. Verified actual neutral render receipts and the same thirteen paired source rows in every one of those sixteen frames give 2.134→1.628% H on fit and 2.337→1.482% H on held-out; actual paired width error 3.717→2.270% H and 4.499→2.144% H respectively. Some individual fit frames regress slightly, two nearly profile frames are unchanged, the observed obliques show most useful change. Full actual skin-boundary mean across the original 32 registered views, using equal angle-bin averaging, also improves 1.865→1.698% H fit and 1.825→1.694% H held-out. These are imperfect silhouette/skin-mask diagnostics, not a resemblance score. Physical ear area remains stylized and central chin/neck identity, large iris and brow expression, hair foreground and shoulder appearance are still not the same as the source.

The new ordinary GLB SHA-256 `2bd9c12b25c23d71597775f67ba65e57352e99eea5b0dfdec6b9b945538e939d` (8,372,644 B). Real head retains 16952 triangles / 8602 positions and the exact former index stream; 1320 actual neutral vertices change x by at most .03200001 H. All 1024 actual eye-ring and 256 mouth-ring positions remain exactly equal to R70 in **all nine actual tested GLB morph-weight combinations**, including mixed/partial blink and mixed mouth. 1220 of 1322 true ear-label vertices move in x. All 73 physical hair position/index arrays and 13 primary garment arrays are bit-identical as audited. Explicit frozen reference geometry for the already validated hair clearance/side-curtain guide prevents an inadvertent hairstyle recook during this face-only edit. The actual nine full head and anterior fixed-hair collision tests are zero strict non-coplanar interior triangle crossings, and the previous posterior 165 named exact contact tuples retain byte-identical JSON despite the local side-head motion. Zero in these scoped tests does not imply global contact clearance or cloth dynamics.
Actual neutral render geometry receipt: bare shape `0ceeaa62c97f3fce00dbfdafb96621629d69cd73412308b57ecb65d38e04e1fe` (306,664 B), dressed `8b38712144b7b748b77cbb5a58c824ea09472ee859b1ad3810be3b90e61bc4dd` (74 physical meshes, 1,400,619 B). The actual standard GLTFLoader reloads all 28 driven objects, four morph targets, two clips, and true geometry; all 15 rendered expression/angle checks remain fixed geometry, no image overlay.

Reproduce only with externally supplied private reference observations, never embedded in the source repository:

```sh
python scratch/manju/tools/manju/fit-cheek-lateral.py /private/r70-audit/head-geometry.json /private/bare.mp4 /private/dense-cameras.json /private/r71-parameter-scan.json
node scratch/manju/tools/manju/check-cheek-sculpt.mjs
node scratch/manju/tools/manju/check-layered-hair.mjs /private/r71-audit --fringe=observed67 --eye-faceted --eye-ink --ear-lobe=rim --ear-ink-topology --cheek-fit
node scratch/manju/tools/manju/export-semantic-morph.mjs /private/r71-portable --ear-retopo --face-balanced --eye-sculpt --eye-faceted --eye-ink --ear-lobe=rim --ear-ink-topology --layered-hair --fringe=observed67 --cheek-fit
python scratch/manju/tools/manju/check-observed-portable.py /private/r71-portable/semantic-rig.glb /private/r71-audit /private/r71-portable/portable-exact.json
python scratch/manju/tools/manju/check-hair-front-poses.py /private/r71-portable/semantic-rig.glb /private/r71-audit/mesh-audit-input.json /private/r71-portable/front-poses.json
python scratch/manju/tools/manju/check-posterior-contact.py /private/r71-audit/mesh-audit-input.json /private/r71-audit/head-geometry.json /private/r71-audit/posterior-after.json
node scratch/manju/tools/manju/build-calibrated.mjs
python scratch/manju/tools/manju/capture-face-calibrated.py /private/bare.mp4 /private/dense-cameras.json /private/r71-view --baseline semantic-face-sculpt-balanced-eye-faceted-aperture-ink-earlobe-ear-rim-earink-ear-topology-retopo-fork --candidate semantic-face-sculpt-balanced-eye-faceted-aperture-ink-cheek-earlobe-ear-rim-earink-ear-topology-retopo-fork --baseline-audit /private/r70-audit --candidate-audit /private/r71-audit
python scratch/manju/tools/manju/measure-cheek-lateral.py /private/bare.mp4 /private/dense-cameras.json /private/r71-parameter-scan.json /private/r71-view --baseline semantic-face-sculpt-balanced-eye-faceted-aperture-ink-earlobe-ear-rim-earink-ear-topology-retopo-fork --candidate semantic-face-sculpt-balanced-eye-faceted-aperture-ink-cheek-earlobe-ear-rim-earink-ear-topology-retopo-fork
STUDY_FRINGE=observed67 STUDY_INK=1 STUDY_APERTURE=1 STUDY_FACETED=1 STUDY_CHEEK=1 STUDY_EAR=rim STUDY_EAR_INK=topology node scratch/manju/tools/manju/build-hair-calibrated.mjs
python scratch/manju/tools/manju/capture-hair-calibrated.py /private/hair.mp4 /private/hair-cameras.json /private/r71-dressed --expected-audit /private/r71-audit --variant observed67
node scratch/manju/tools/manju/build-morph-readback.mjs
python scratch/manju/tools/manju/capture-morph-readback.py /private/r71-portable/semantic-rig.glb /private/r71-morph-view
```

Independent R71 readback reverified the identical 1191 actual attribute keys, with changes confined to the head, outline and eight attached ear-ink tubes (30 attribute streams); every actual ocular/mouth component and all 73 hair attributes are exactly equal. The eight actual ear-ink centerline paths, reconstructed from the standard output tube rings/midpoints and measured to the final triangle surface, remain within .0023295 H (zero sampled point farther than .0025 H), improving earlier local clearance. Independent full posterior exact pair comparison confirms 165 old/165 new, no tuple added or removed; independent high-risk near-blink and mixed blink-mouth have zero full-head strict self-cross and zero anterior fixed-hair cross. Source/actual visual comparison and portable morph re-read support the localized change. Source f16 local error rises 1.51→1.73% H; round side cheek, ear concha contrast and overall shape still need work.

## Anterior actual mandible arc (R72)

R71 improved lateral cheek/pinna width but did not directly refine the point and curvature of the front lower jaw. R72 reconstructs the exact descendant path of the front portion of the original `head-neck-dense.json` semantic mandible ring from the two Catmull–Clark subdivision-level labels, retaining the true existing head connectivity. A bright source skin termination or dark/neck transition occurring in a narrow fixed band around the previous actual projected arc is observed once, with three-pixel confirmation; this is an observed appearance proxy, not exact correspondence to a hidden 3D surface or all the source silhouette. Source camera and shared head pose remain frozen. A two-amplitude spatial field (positive Y; maximum .020482 H) was fitted on twelve source frames only: central amplitude .00446402727735729 H, lateral .01983743355996749 H. The lateral jaw rises more strongly than the central chin to emphasize the stylized point. All four retained held-out frames are independent of that amplitude selection. No runtime camera, reference image, or per-view shape correction.

Observed fixed refined-ring projection errors in source half-resolution raw pixels (360×640 sampling): 4.0442→2.1052 fit, 4.1170→2.1090 held-out. Verify the independent true render, not only the projected ring: for observed source jaw points with actually visible bright background below (not the neck-overlap part), 73/80 fit and 29/30 held-out points have paired real rendered skin edges at the same fixed x; fit 4.8021→2.4178 px, held-out 4.7558→2.3631. Seven fit and one held-out source-qualified points were unmeasurable on one or both real renders and are retained as missing, not assigned a score; f38 regression .50→2.51 px remains reported. Overall actual 32-view equal angle-bin skin contour (including the neck union) slightly regresses 1.698→1.755% H fit and 1.694→1.734% H held-out. These complementary measures support the specific visible lower-jaw result; not a whole-face win. Raw line/actual ring overlay and source/prior/new actual rendering are separate evidence.

Real standard GLB SHA-256 `a70d5a8b8968c35a165f0e9d595c9e58de8012055f6035b35adf3c4df43eba4c` 8,372,644 B. Only 419 Y positions change on the 8602V / 16952tri head; true 73 hair, 13 garment geometry and all 2602 actual eye/mouth/ear semantic positions remain exactly equal in nine actual GLB pose samples. All nine full-head self and fixed physical-hair anterior crossing gates zero; previous posterior 165 exact tuples byte-identical. Independent binary audit confirms 1191 attribute keys unchanged as a set and changes only on the head/outer shell (14 streams), every hair attribute unchanged. 936 changed faces are non-degenerate and retain consistent winding (minimum normal dot .89790); all 256 existing actual head boundary points including neck, eye, mouth unchanged. No movement below y −.021 H or in the posterior comparison ROI. Independent actual changed jaw / 13 clothes strict triangle test in neutral, wide mouth and combined blink-mouth all zero. Independent high-risk near-blink and mixed poses also have zero full head self and front hair crossings. Real ordinary GLTFLoader 28 driven objects and 15 expression renders reverified. No neck hole, no per-view geometry. Source chin/neck ink and contrasting fixed neck shadow are still not reproduced, as are many artistic differences in forehead/hair/eyes. The selected result is a bounded localized geometry milestone.

```sh
# Both head and head-labels are produced by check-layered-hair (actual neutral).
python scratch/manju/tools/manju/fit-mandible-arc.py /private/r71-audit/head-geometry.json /private/r71-audit/head-labels.json /private/bare.mp4 /private/dense-cameras.json /private/r72-arc-report.json
node scratch/manju/tools/manju/check-mandible-sculpt.mjs
node scratch/manju/tools/manju/check-layered-hair.mjs /private/r72-audit --fringe=observed67 --eye-faceted --eye-ink --ear-lobe=rim --ear-ink-topology --cheek-fit --jaw-fit
node scratch/manju/tools/manju/export-semantic-morph.mjs /private/r72-portable --ear-retopo --face-balanced --eye-sculpt --eye-faceted --eye-ink --ear-lobe=rim --ear-ink-topology --layered-hair --fringe=observed67 --cheek-fit --jaw-fit
python scratch/manju/tools/manju/check-observed-portable.py /private/r72-portable/semantic-rig.glb /private/r72-audit /private/r72-portable/portable-exact.json
python scratch/manju/tools/manju/check-hair-front-poses.py /private/r72-portable/semantic-rig.glb /private/r72-audit/mesh-audit-input.json /private/r72-portable/front-poses.json
python scratch/manju/tools/manju/check-posterior-contact.py /private/r72-audit/mesh-audit-input.json /private/r72-audit/head-geometry.json /private/r72-audit/posterior-after.json
node scratch/manju/tools/manju/build-calibrated.mjs
python scratch/manju/tools/manju/capture-face-calibrated.py /private/bare.mp4 /private/dense-cameras.json /private/r72-view --baseline semantic-face-sculpt-balanced-eye-faceted-aperture-ink-cheek-earlobe-ear-rim-earink-ear-topology-retopo-fork --candidate semantic-face-sculpt-balanced-eye-faceted-aperture-ink-cheek-jaw-earlobe-ear-rim-earink-ear-topology-retopo-fork --baseline-audit /private/r71-audit --candidate-audit /private/r72-audit
python scratch/manju/tools/manju/measure-mandible-render.py /private/bare.mp4 /private/dense-cameras.json /private/r72-arc-report.json /private/r72-view --baseline semantic-face-sculpt-balanced-eye-faceted-aperture-ink-cheek-earlobe-ear-rim-earink-ear-topology-retopo-fork --candidate semantic-face-sculpt-balanced-eye-faceted-aperture-ink-cheek-jaw-earlobe-ear-rim-earink-ear-topology-retopo-fork
STUDY_FRINGE=observed67 STUDY_INK=1 STUDY_APERTURE=1 STUDY_FACETED=1 STUDY_CHEEK=1 STUDY_JAW=1 STUDY_EAR=rim STUDY_EAR_INK=topology node scratch/manju/tools/manju/build-hair-calibrated.mjs
python scratch/manju/tools/manju/capture-hair-calibrated.py /private/hair.mp4 /private/hair-cameras.json /private/r72-dressed --expected-audit /private/r72-audit --variant observed67
node scratch/manju/tools/manju/build-morph-readback.mjs
python scratch/manju/tools/manju/capture-morph-readback.py /private/r72-portable/semantic-rig.glb /private/r72-morph-view
```

## Fixed physically cast neck tone and conformal mandibular ink (R73)

R72 corrected the actual anterior jaw arc but the source neck was still much more contrasting and its lower-jaw line clearer. R73 changes **no existing physical or animated shape**. The first optional role material selects a camera-independent shadow baked from four fixed local-space area-light directions, ray-cast against the actual neutral indexed head topology. Two adjacency smoothing passes suppress irregular triangle stair-steps in the shadow weight, and a role-specific anatomical mask limits paint to existing upper/lower neck, with a fade towards the actual chin and neckline. The immutable neutral occluder is shared across expression poses; source images, view angles, and camera positions never enter the material. RGB vertex colors export directly in ordinary GLB. The original R72 default is kept and the optional tone stages can be reproduced.

Three initial directions with no lower-neck fade were actually rendered; the lowest fit error was 20.87 vs prior21.18, but held error regressed 20.44→20.67 and the upper/lower cast region was visibly too dark (~.74 of measured pixels vs reference ~.40). That intermediate result is not selected. A later fixed ray direction set `[[.92,1,.52],[.72,1,.52],[1.08,1,.52],[.92,1,.36]]`, graph-smoothed occlusion and three fixed physical lower neck fades (long/medium/short) were compared on the same actual physical visible neck mask. The short fade is selected on the twelve fit views' registered raw source color error only. All four angular holdouts are kept separate. Actual fit RGB channel MAE 21.1766→16.5303, held 20.4370→16.0310; dark-region overlap IoU .04805→.54692 fit and .04821→.56159 held. Three actual fit frames regress: #226 14.763→16.236, #16 15.210→16.110, #225 14.830→16.435. Candidate remains too dark/widely shaded (.6090 fit/.5846 held dark fraction vs source .4096/.3967), flatter and softer than the original's sharply drawn shadow, and this metric only measures valid source skin at the independently rendered visible anatomical support, not face or costume resemblance.

A separate optional fixed jaw outline follows 41 **existing real subdivided anterior mandibular edge points**, with .0011 H center offset along actual vertex normals, nominal .0018 H radius and tapered endpoints. It is actual thin 3D surface ink rather than a view-facing line or fixed image overlay. Same head geometry and vertex color with/without new ink. For source-only dark line observations in the actual registered mandibular transition band, distance to nearest dark actual render (half-resolution source pixels, capped at 12): 191 fit points 2.661→1.488 px and 66 held 2.598→1.251 px; fraction ≤2px improves .497→.681 fit and .424→.697 held. This diagnostic is not an entire silhouette score and does not by itself count extra line elsewhere. Actual 32 fully registered images, raw/prior/tone/ink comparisons, nine dressed views and fifteen independently loaded standard expression pictures are inspected.

Actual ordinary GLB `ac0cee16dcc91252b3d2b21a1ec7fbdb7825ed628dca0fcaab055fc29110afa4` 8,407,396 B. Independent exact binary readback: among all 1191 pre-existing attribute keys, only the connected head `COLOR_0` is changed (1768 rows); all other existing 1190 streams, including all physical head/eye/mouth/ear/73 hair/13 clothes XYZ, normals, indices, UV, true morph deltas and 56 animation channels' time/value bytes, remain exactly the R72 asset. New semantic_075_fixed_mandibular_surface_rim adds four accessors only (P/N/UV/I), 791 vertices / 1344 triangles with no degeneracy (min area 3.4964e−7 H²), no strict intrinsic triangle crossing and zero strict crossing of the new stroke with the previous 73 physical hair and 13 primary garment members. Actual stroke seam ring first/last points coincide; independent reconstruction of 113 centers and 112 adjacent midpoint queries gives 225 distances to actual standard head triangles: maximum .001124113 H, mean .001094443 H, zero >.0025 H in all nine sampled true GLB expressions. Intentional tiny line embedding on the skin is not a general face contact-clearance or dynamic cloth claim. Ordinary GLTFLoader still drives all 28 former morph components and two original clips. Source test verifies fixed skin-tone color slots and true stroke geometry identical in neutral, near-blink and wide mouth.

R73 source actual WebGL neutral head receipt, independent standard asset vertex `COLOR_0` digest `2bbc1235ccb9f139afa50cd290af6c83f3ffc80526dbec2dd03d27e47785d6ab` and new actual jaw ink geometry receipt `10875323d10f932a4313e7213e6ad2c6d88fdfb2abf2a542c9ef9485e18c789f` independently match the ordinary GLB before rendering; prior color digest `072a9061bef077af9bb4dea42f0611a5fdef2408e82c1bd130abccbdcbcc553b`. The earlier shared geometry receipt is still neutral XYZ/index only. Role capture separately checks the head-color digest from actual GLB accessor and the new jaw stroke geometry receipt. Independent QA re-decoded all actual selected raw source observations and matched the numerical diagnostics, all old geometry/shape/animation streams, true attached line and normal appearance. This is a scoped fixed material and attached ink milestone; source hair, eyes, ears, overall proportions and dynamic lighting are still unfinished.

```sh
node scratch/manju/tools/manju/check-neck-tone.mjs
node scratch/manju/tools/manju/check-layered-hair.mjs /private/r73-audit --fringe=observed67 --eye-faceted --eye-ink --ear-lobe=rim --ear-ink-topology --cheek-fit --jaw-fit --neck-tone=short --jaw-ink
node scratch/manju/tools/manju/export-semantic-morph.mjs /private/r73-portable --ear-retopo --face-balanced --eye-sculpt --eye-faceted --eye-ink --ear-lobe=rim --ear-ink-topology --layered-hair --fringe=observed67 --cheek-fit --jaw-fit --neck-tone=short --jaw-ink
python scratch/manju/tools/manju/check-observed-portable.py /private/r73-portable/semantic-rig.glb /private/r73-audit /private/r73-portable/portable-exact.json
python scratch/manju/tools/manju/check-neck-tone-portable.py /private/r72-portable/semantic-rig.glb /private/r73-portable/semantic-rig.glb /private/r73-audit /private/r73-portable/standard-style-full-check.json
node scratch/manju/tools/manju/build-calibrated.mjs
python scratch/manju/tools/manju/capture-neck-tone.py /private/r72-portable/semantic-rig.glb /private/r73-portable/semantic-rig.glb /private/dense-cameras.json /private/r72-arc-report.json /private/r73-view --full-ink
python scratch/manju/tools/manju/measure-neck-tone.py /private/bare.mp4 /private/dense-cameras.json /private/r72-arc-report.json /private/r73-view
python scratch/manju/tools/manju/measure-jaw-ink.py /private/bare.mp4 /private/dense-cameras.json /private/r72-arc-report.json /private/r73-view
STUDY_FRINGE=observed67 STUDY_INK=1 STUDY_APERTURE=1 STUDY_FACETED=1 STUDY_CHEEK=1 STUDY_JAW=1 STUDY_NECK_TONE=short STUDY_JAW_INK=1 STUDY_EAR=rim STUDY_EAR_INK=topology node scratch/manju/tools/manju/build-hair-calibrated.mjs
python scratch/manju/tools/manju/capture-hair-calibrated.py /private/hair.mp4 /private/hair-cameras.json /private/r73-dressed --expected-audit /private/r73-audit --variant observed67
node scratch/manju/tools/manju/build-morph-readback.mjs
python scratch/manju/tools/manju/capture-morph-readback.py /private/r73-portable/semantic-rig.glb /private/r73-morph-view
```

## Fixed physical upper side-lock and main-fringe arc refit (R74)

The R73 head/neck/ear/eye and tone-plus-ink asset is held exactly fixed. Source frontal/oblique views continue to show too much exposed model forehead and overly simplified large middle locks. Determine approximate direction from **actual earlier rendered physical hair ID** and the raw source dark / model exposed-skin mismatch (x100..419/y175..294). The nearest previous actual strand is only a proxy for an adjacent shape discrepancy, not verified source strand identity. Use six fixed fit yaw observations only, not the three held-out views, to estimate a small object-space direction through orthographic x cos(yaw) − z sin(yaw). No camera, mask or source image enters the actual new geometry.

Right long lock upper segment's observed missing-dark direction consistently projects left about 4–7px and upward about 2–3px; a fitted fixed displacement approximate H-vector [−.0144043, .00951923, .01610816] is smoothly applied only to upper actual sections. Lock-only candidate gave good nine-angle real fit and held improvement (dark difference totals 26912→25627 fit, 13085→12432 held) with zero new head/self, unchanged old cloth tuples. A five-lock combined trial improved image dark difference (24599 fit/11963 held) but had **34 new full splayed/head triangle crossings and 13 actual visible anterior face crossings in every one of nine tested expressions**. The last narrow wisp increased interacting layers and is deliberately left in its former real shape. That intermediate trial is rejected, not the selected build.

Selected `groom-safe` applies the fixed upper right lock motion plus principal sweep middle arc, narrowed returning fork exposed right rail, and small splayed middle arc. Actual observed splayed/head intrusions are restricted to y≈.65–.74 H with maximum measured anterior surface deficit +.000647 H; a local smooth +.0055 H depth margin restores physical shape, not visual masking. The numerical shape adjustment never recomputes hair or eyes according to camera longitude.

Four physical pieces and both endcaps remain indexed, closed and coherent. Principal sweep (240 position rows, max .016626 H), slim returning fork (209 rows, max .006500 H), splayed far fringe (276 rows, max .014854 H), right long lock (108 rows, max .023613 H) are the only edited solid pieces. Every other physical hair geometry, all 13 primary clothing surfaces, earlier connected head and fixed COLOR_0 and jaw ink, all eye/mouth/ear shape targets and all standard index/UV arrays of the four edited physical meshes remain exact. Both actual most-first and most-last 12 point rings and both true cap centers are fixed on all four pieces. The R30 extended right lock has its first actual root ring/cap fixed; separately note that earlier added intermediate extension rings 1/2 and the original body's first ring 3 share clamped longitudinal UV v=0. Their actual points are **not** fixed here; respective max changes .01938/.02361/.02361 H, even though existing UVs and the true most-first ring/endcap remain exact. This is a shape edit of an intermediate root path, not an assertion that every extended root-ring point stayed put.

True strict contacts on the selected four actual solids against the full existing hair/head/garment assembly improve full 3172→3118 (490 new/544 removed exact tuples), declared front 873→809 (451 new/515 removed). Selected solid self0 and full-head strict cross0. Principal sweep / central thin blade improves 156→136 full and 57→37 front; wisp/splayed194→148 full, 81→35 front. Some other existing layer overlaps increase (e.g., principal/inner crown 18 220→242; inner crown 3/right lock90→96); these are explicitly not an all-hair clearance result. Existing other/front clothing contact tuples (248) are retained exactly, no new. Previously validated static posterior shoulder/body garment ROI remains zero; posterior head contact tuples remain the same exact 165. Standard-asset nine actual fixed-hair/real head morph-weight samples all have zero anterior face crossings. Changed hair triangles are well separated from the newly attached R73 lower jaw ink. Independent QA directly re-read all physical geometry and high-risk near/combined head and front-hair gates.

Actual fixed-camera full dark mismatch improves six fit frames 26912→24902 (7.47%), independent three held-out 13085→12010 (8.22%), every one of nine observations improves relative to R73, though some local pixels worsen (fit 2883 improvements / 873 worsening, held 1491 / 416). Actual forehead visible-skin IoU mean .21002→.24131 fit, .21542→.25802 held. Model still exposes 15403/7613 skin pixels versus source 6844/3560 across fit/held; style, fine hair shape and full head likeness are unfinished. The source has no trustworthy opposing-angle calibrated evidence in the hair clip, so standard 12-direction turntable views are qualitative checks only, not additional source-view scores.

Actual ordinary GLB `11fe72e471a08c4c2cef62f33615bf543bf4c45f63b4f6c878b06542a03b2a90` 8,407,396 B. Exact 1195 accessor-key identity; 30 streams change (four actual hair bodies and ten actual derived outline/ink/glint meshes only). Every other actual attribute, 56 original animation channels and existing standard shape keys, head material/ink and all 69 other hair bodies are exact. The physical hair indices, UV, 73/13/16952 standard geometry receipt all match. Same actual neutral browser geometry receipt cf05c2f96a6c5dea63edfc425e4152d63f35d69dcfd9d4140401fc245d53d4ff, 74 physical named streams / 1,400,619 bytes, with explicit `groom-safe` flow configuration.

**Decoration limitation:** the actual clipped pigment mesh `hair_detail_035` is a regenerated non-indexed local surface glint (126 vertices/42 triangles) on splayed physical parent. Its array vertex index is not retained geometric identity from the previous clipping because different parent triangles were selected/intersected; maximum apparent indexed XYZ difference .107307 H does not imply a detached light. Independent actual old/new point-to-parent triangles maximum stays .00180004/.00180002 H, zero farther than .005 H. Its own non-adjacent strict triangle crossings increase from 11 to 19 (old overlap plus new 8). This is not included in the 73 physical-solid self-intersection claims. Real six observed local crown crops find no obvious new detached streak/large edge-break/jagged regression, but source highlight style is still finer/smoother. A focused independent-standard-object visibility diagnostic at 620px yaw0/20/40/60 toggles only actual detail035 (not geometry modification): visible >5 RGB material-difference pixels old→new 1540→1585, 1638→1697, 1550→1618, 1292→1347; connected components of at least 2 px 1→1, 2→1, 1→1, 2→2; one-pixel islands new1/1/2/0. Keep this bounded physical hair milestone with separately queued continuous vertex-normal surface pigment treatment. Do not report all decorations clear or overall likeness finished.

```sh
python scratch/manju/tools/manju/fit-fringe-flow.py /private/hair-cameras.json /private/r73-dressed /private/r74-direction-fit.json
node scratch/manju/tools/manju/check-layered-hair.mjs /private/r74-audit --fringe=observed67 --fringe-flow=groom-safe --eye-faceted --eye-ink --ear-lobe=rim --ear-ink-topology --cheek-fit --jaw-fit
python scratch/manju/tools/manju/check-fringe-flow-contact.py /private/r73-audit /private/r74-audit --check
node scratch/manju/tools/manju/export-semantic-morph.mjs /private/r74-portable --ear-retopo --face-balanced --eye-sculpt --eye-faceted --eye-ink --ear-lobe=rim --ear-ink-topology --layered-hair --fringe=observed67 --fringe-flow=groom-safe --cheek-fit --jaw-fit --neck-tone=short --jaw-ink
python scratch/manju/tools/manju/check-observed-portable.py /private/r74-portable/semantic-rig.glb /private/r74-audit /private/r74-portable/portable-exact.json
python scratch/manju/tools/manju/check-hair-front-poses.py /private/r74-portable/semantic-rig.glb /private/r74-audit/mesh-audit-input.json /private/r74-portable/front-poses.json
python scratch/manju/tools/manju/check-posterior-contact.py /private/r74-audit/mesh-audit-input.json /private/r74-audit/head-geometry.json /private/r74-audit/posterior-after.json
python scratch/manju/tools/manju/check-garment-contact.py /private/r74-audit/mesh-audit-input.json /private/r74-audit/garment-geometry.json /private/r74-audit/garment-after.json
python scratch/manju/tools/manju/check-fringe-flow-portable.py /private/r73-portable/semantic-rig.glb /private/r74-portable/semantic-rig.glb /private/r73-audit /private/r74-audit /private/r72-audit/posterior-after.json /private/r74-portable/binary-flow-recheck.json
STUDY_FRINGE=observed67 STUDY_FRINGE_FLOW=groom-safe STUDY_INK=1 STUDY_APERTURE=1 STUDY_FACETED=1 STUDY_CHEEK=1 STUDY_JAW=1 STUDY_NECK_TONE=short STUDY_JAW_INK=1 STUDY_EAR=rim STUDY_EAR_INK=topology node scratch/manju/tools/manju/build-hair-calibrated.mjs
python scratch/manju/tools/manju/capture-hair-calibrated.py /private/hair.mp4 /private/hair-cameras.json /private/r74-dressed --expected-audit /private/r74-audit --variant observed67
python scratch/manju/tools/manju/measure-fringe-form.py /private/hair-cameras.json /private/r73-dressed /private/r74-dressed
node scratch/manju/tools/manju/build-morph-readback.mjs
python scratch/manju/tools/manju/capture-portable-hair.py /private/r74-portable/semantic-rig.glb /private/r74-turntable --steps 12 --still-only
python scratch/manju/tools/manju/capture-morph-readback.py /private/r74-portable/semantic-rig.glb /private/r74-morph-view
```

## Fixed crown envelope with contact-anchored physical shape (R75)

The original video upper dark-hair outline is visibly too narrow on R74.
Use the same nine previously accepted real registered views, and the same
shared pose/offset/scale already determined by actual visible face landmarks.
At raw rows y=105,110,...,180 (520px render), take the left and right dark
silhouette edge. Fit only the original six fit frames; the three independent
held views never determine a parameter. This diagnostic is a source-dark
proxy, not verified strand segmentation. From actual 30,418 prior physical
vertices and projected indexed upper edges, a global fixed object-space
field adjusts x by w*(sx*x+dx), z by w*(sz*(z+.025)+dz), y by w*dy. The
smooth spatial window w uses y .68..1.115H and distance from the crown axis;
its first five genuine section rings fade gradually from the fixed root.
The parameters [sx,sz,dx,dz,dy] are [.05900418529525539,
-.02199105021648921,.035773826393425544,.004012919676005263,
.025564740948643305]. The prior closed scalp remains entirely fixed. The
frozen projected-only trial reproducibly improves fit from 11.975932 to
6.332020 px and held from 13.361190 to 6.459189. It is **not** the actual
selected geometry: that first root-faded candidate had 309 new true head
intersection triangle pairs, despite reducing total touched old head contact
896 to 514. It is rejected rather than masking those contacts in render.

The selected `observed75` version uses the actual head-contact triangles
of the first candidate and R74 to protect 385 pre-existing physical vertex
anchors on sixteen named ribbons; taper from their unchanged values over
five edges of the genuine indexed triangle graph. The new actual physical
geometry is the fixed field plus this contact-bound transition, authored
once with no camera input. Forty-two solids have 5,824 position rows and
12,920 affected triangles changed (max displacement .06345210 H). Thirty-one
other physical solids, including the entire closed-root/scalp cap, remain
exact. All forty-two most-first twelve-point section rings and true root
centres, and all 385 protected points, remain exactly fixed. All last rings
and actual tip centres also remain exact except minor motion on **inner crown
overlap 1 / hair_02** (last-ring max .00078503 H, tip .00023046 H). Topology,
physical UVs and indices of all solids remain exactly unchanged. Actual
changed-solid strict self-intersections remain zero, no new degenerate faces
or local normal flips (minimum old/new face-normal dot .180136).

The strict test uses the same union of actual affected triangles against
the complete 116,988-triangle physical assembly before and after (including
the real head and 13 primary garments). On the 12,920 affected triangles,
strict noncoplanar contacts decrease 15,330→13,665 (6,752 new and 8,417 removed
exact triangle tuples, **all hair against hair**). The touched triangles have
zero strict pairs against the entire actual head or garments in both states.
Thus existing exact head/garment contact tuples on unchanged triangles remain
exact, including deliberate former embedded-root contacts and the separate
validated 165 posterior-head contacts/zero static back-garment scope. The
actual nine standard morph weights remain zero for the tested anterior face
against all 73 hair solids. Independent direct ordinary-GLB readback of
higher-risk blinkNear and blinkMouth also shows zero affected crown triangles
against the whole real posed head. This is not a claim of no cross-layer,
coplanar, continuous motion or global garment collisions.

Actual registered browser local geometry is independently hash-bound to the
same indexed audit (74 meshes, 1,400,619 B, SHA256
10999eadf00229d5182ec123639160c7142c684c9c8a6c33d3b396b77f7ed6ce). All nine true
reference PNGs are byte-identical to R74. In the genuine renders, all 96/96
fit and 48/48 held y rows are jointly measurable. Mean outline edge mismatch
falls 11.854167→6.385417px fit and 13.458333→6.822917px held; every individual
camera improves. Upper dark-pixel mismatch 10,656→5,842 fit and 6,099→3,140 held;
the separate lower forehead dark mismatch is 24,902→24,782 / 12,010→11,945.
These visible two-dimensional diagnostics are not a whole-head similarity
score. The transformed crown looks fuller and closer to the actual video
silhouette, without obvious new holes in the independent actual 12-angle
standard turntable, but the top still has some unnatural strand bulges, the
central bangs remain too thick and the eyebrow-region/side highlights
too coarse. No opposite/rear source view was invented to score this change.

The actual ordinary GLB is 8,400,328 B, SHA256
558d0790f08a9822b287d1221c11dd166ff46ebc706e0163014c5bdceab0d062. Independent
readback shows all 241 standard node identities and 1,195 accessor identities
unchanged; 277 attributes of 109 actual hair physical/derived nodes change.
All cranial 16,952-triangle head, 13 actual garments, labels, 56 actual
animation stream channels, target names/indices/weights and node transforms
retain previous values. All 73 actual hair meshes exactly match the indexed
physical audit. Four actual expression targets and the two original clips
remain directly readable in standard GLTFLoader; actual 12 neutral and 15
expression views were inspected. Non-indexed decorative glints are a distinct
scope: independent 40 actual glint meshes, old/new 926/828 triangles, each
attached to its real parent surface within .001800045/.001800034H; none
farther than .005H, no degenerate; aggregate strict nonadjacent decoration
self-crossings 228→228, with individual additions/removals (detail035 19→16,
detail039 0→9). They are **not** claimed intersection-free. All earlier
limits on the unfinished face, rear reference ambiguity, and animation
coverage continue to apply.

```sh
python scratch/manju/tools/manju/fit-crown-envelope.py /private/hair-cameras.json /private/r74-audit /private/r74-view /private/r75-projected-report.json
node scratch/manju/tools/manju/check-layered-hair.mjs /private/r75-audit --fringe=observed67 --fringe-flow=groom-safe --crown-form=observed75 --eye-faceted --eye-ink --ear-lobe=rim --ear-ink-topology --cheek-fit --jaw-fit
node scratch/manju/tools/manju/export-semantic-morph.mjs /private/r75-portable --ear-retopo --face-balanced --eye-sculpt --eye-faceted --eye-ink --ear-lobe=rim --ear-ink-topology --layered-hair --fringe=observed67 --fringe-flow=groom-safe --crown-form=observed75 --cheek-fit --jaw-fit --neck-tone=short --jaw-ink
python scratch/manju/tools/manju/check-observed-portable.py /private/r75-portable/semantic-rig.glb /private/r75-audit /private/r75-portable/portable-exact.json
python scratch/manju/tools/manju/check-crown-form.py /private/r74-audit /private/r75-audit /private/r74-portable/semantic-rig.glb /private/r75-portable/semantic-rig.glb /private/r75-portable/crown-form-full-check.json
python scratch/manju/tools/manju/check-hair-front-poses.py /private/r75-portable/semantic-rig.glb /private/r75-audit/mesh-audit-input.json /private/r75-portable/front-poses.json
STUDY_FRINGE=observed67 STUDY_FRINGE_FLOW=groom-safe STUDY_CROWN_FORM=observed75 STUDY_INK=1 STUDY_APERTURE=1 STUDY_FACETED=1 STUDY_CHEEK=1 STUDY_JAW=1 STUDY_NECK_TONE=short STUDY_JAW_INK=1 STUDY_EAR=rim STUDY_EAR_INK=topology node scratch/manju/tools/manju/build-hair-calibrated.mjs
python scratch/manju/tools/manju/capture-hair-calibrated.py /private/hair.mp4 /private/hair-cameras.json /private/r75-view --expected-audit /private/r75-audit --variant observed67
python scratch/manju/tools/manju/measure-crown-form.py /private/hair-cameras.json /private/r74-view /private/r75-view
node scratch/manju/tools/manju/build-morph-readback.mjs
python scratch/manju/tools/manju/capture-portable-hair.py /private/r75-portable/semantic-rig.glb /private/r75-turntable --steps 12 --still-only
python scratch/manju/tools/manju/capture-morph-readback.py /private/r75-portable/semantic-rig.glb /private/r75-morph-view
```

## Fixed lower splayed fringe taper and centerline (R76)

The real physical hair-ID render in R75 identifies the conspicuous bulbous
strand next to the eyebrow as **hair_35 / splayed far fringe**, rather than
an eye geometry problem. Inspect actual indexed section rings 29–36. Their
largest transverse radius was .05149, .03436, .03890, .04642, .04882,
.03397, .03611, .000396 H: a clear secondary enlargement immediately above
the tip in a strand that ought to taper. Hold the actual ring center and
minor cross-sectional direction while changing only the major axis width
at six lower rings; derive the axis by covariance power iteration of the
actual physical section vertices. A 0.8 power taper created 21 new strict
hair-layer intersections and is rejected. Both linear and 1.25 power
candidate shapes are actually collision-free in the changed faces, but the
linear candidate's true registered lower-front dark mismatch improved only
24,782→24,634 fit and regressed 11,945→11,964 held. The more natural tapered
shape alone is not selected simply by the fit score.

Perform one further bounded measurement using the **actual** linear
candidate's lower visible strand ID and source dark-mask mismatch. Estimate
an object-space tip direction from the six fit views only (actual inverse
mask-warp approximation; not the final geometry). In that proxy, the
fixed direction [−.030,−.013,+.030] H improves 3,794→3,113.7543 fit and
2,070→1,661.5357 held. Apply that one measured fixed 3D displacement with
smooth lower-ring fade, moving the actual last ring and tip cap together.
No output pixels, cameras, or reference masks determine the actual shape
at runtime. Stop the single-strand study at this selected `shifted` result.

Only 97 real POSITION rows on one physical solid change against R75,
204 affected triangles, maximum displacement .05752954 H. All original
indices and actual physical UV/color arrays, the first 29 complete
12-point section rings and root cap, 72 other physical solids and their
attachment geometry remain exact. The twelve points of the last ring and
the actual tip cap do **move** with the specified rigid fixed terminal
translation (actual cap delta [−.030,−.01300001,+.030] H). The true revised
major radii become .05149, .04414, .03678, .02942, .02207, .01471, .01115,
.000396 H, strictly monotonic. The actual selected solid has minimum triangle
area 2.15989e−8 H², minimum corresponding old/new normal dot .411679,
zero flipped/degenerate and self-intersecting triangles in the strict gate.
The same 204 affected real assembly faces against all 116,988 actual
triangles have zero strict contacts both before and after, without hiding
hair layers; therefore existing exact head/garment and unchanged layer
contact tuples remain untouched. Author and independent QA re-read the real
R76 GLB and actual head weights; all nine samples (neutral, four end weights,
partial, blink/mouth mixed and combined) have zero changed-face crossings
against the complete real head. The separately scoped existing whole-hair
anterior guard also passes all nine. Do not extrapolate to untested dynamic
cloth, continuous poses, coplanar, tangency, or all-layer clearance.

The actual registered browser vertex/index receipt is 74 meshes/
1,400,619 B, SHA256 25045096010266550861a4c890474b59fa2e89ad7f6c180f50a9e241d022f7d4;
true before/after images use the identical nine already accepted source
cameras and shared rigid calibration. Actual fixed-render dark mismatch
x100..419,y175..294 improves 24,782→23,890 fit (3.60%) and
11,945→11,674 held (2.27%). Seven of nine improve, with two explicit side
regressions: frame 192 2,259→2,313 and held frame 198 3,884→3,943. The original
and true candidate images show the repeated swelling on the near eyebrow
strand becomes a smooth sharp taper, visually closer on the frontal and
oblique views. It is still sharper than the source's naturally curved
strand and the side coverage is not matched; the entire character is not
accepted on these local results alone.

The actual standard exported GLB is 8,400,332 B, SHA256
1d93b1eb1ab0e6019cf94902986872b65090f513df42a67d13d2fb21c7598850. Independent
binary readback finds only six changed attributes of the 1,195 old exact
attribute keys: hair_35 POSITION/NORMAL and actual derived outline033 and
stroke034 POSITION/NORMAL. The other 1,189, all 73 physical indices, UV and
COLOR_0, head/ear/eye/mouth/jaw shapes, actual 13 garments, labels and 56
actual animation channels/streams and node transforms remain exact.
The two changed derived shapes are truly attached to the actual physical
parent within .002500042 H (outline, 446 V/888 tri) and .001305466 H (ink,
46 V/44 tri), exactly the old maximum, with zero strict self before/after
and zero points over .005 H. Glint035 attrs remain entirely exact, including
its already documented 16 strict nonadjacent decoration intersections;
these are neither repaired here nor included in solid clearance claims.
Actual independent stock GLTFLoader renders at 0/40/75 neutral and actual
near-blink are inspected and preserve the established facial operation.
No entire-turntable duplicate is necessary for this localized unchanged-topology milestone.

```sh
# Reproduce the measured linear-stage and selected fixed direction.
node scratch/manju/tools/manju/check-layered-hair.mjs /private/r76-linear-audit --fringe=observed67 --fringe-flow=groom-safe --crown-form=observed75 --fringe-taper=linear --eye-faceted --eye-ink --ear-lobe=rim --ear-ink-topology --cheek-fit --jaw-fit
STUDY_FRINGE=observed67 STUDY_FRINGE_FLOW=groom-safe STUDY_CROWN_FORM=observed75 STUDY_FRINGE_TAPER=linear STUDY_INK=1 STUDY_APERTURE=1 STUDY_FACETED=1 STUDY_CHEEK=1 STUDY_JAW=1 STUDY_NECK_TONE=short STUDY_JAW_INK=1 STUDY_EAR=rim STUDY_EAR_INK=topology node scratch/manju/tools/manju/build-hair-calibrated.mjs
python scratch/manju/tools/manju/capture-hair-calibrated.py /private/hair.mp4 /private/hair-cameras.json /private/r76-linear-view --expected-audit /private/r76-linear-audit --variant observed67
python scratch/manju/tools/manju/fit-fringe-tip.py /private/hair-cameras.json /private/r76-linear-audit /private/r76-linear-view /private/r75-view /private/r76-tip-direction.json
node scratch/manju/tools/manju/check-layered-hair.mjs /private/r76-audit --fringe=observed67 --fringe-flow=groom-safe --crown-form=observed75 --fringe-taper=shifted --eye-faceted --eye-ink --ear-lobe=rim --ear-ink-topology --cheek-fit --jaw-fit
node scratch/manju/tools/manju/export-semantic-morph.mjs /private/r76-portable --ear-retopo --face-balanced --eye-sculpt --eye-faceted --eye-ink --ear-lobe=rim --ear-ink-topology --layered-hair --fringe=observed67 --fringe-flow=groom-safe --crown-form=observed75 --fringe-taper=shifted --cheek-fit --jaw-fit --neck-tone=short --jaw-ink
python scratch/manju/tools/manju/check-observed-portable.py /private/r76-portable/semantic-rig.glb /private/r76-audit /private/r76-portable/portable-exact.json
python scratch/manju/tools/manju/check-fringe-taper.py /private/r75-audit /private/r76-audit /private/r75-portable/semantic-rig.glb /private/r76-portable/semantic-rig.glb /private/r76-portable/fringe-taper-full-check.json
python scratch/manju/tools/manju/check-hair-front-poses.py /private/r76-portable/semantic-rig.glb /private/r76-audit/mesh-audit-input.json /private/r76-portable/front-poses.json
STUDY_FRINGE=observed67 STUDY_FRINGE_FLOW=groom-safe STUDY_CROWN_FORM=observed75 STUDY_FRINGE_TAPER=shifted STUDY_INK=1 STUDY_APERTURE=1 STUDY_FACETED=1 STUDY_CHEEK=1 STUDY_JAW=1 STUDY_NECK_TONE=short STUDY_JAW_INK=1 STUDY_EAR=rim STUDY_EAR_INK=topology node scratch/manju/tools/manju/build-hair-calibrated.mjs
python scratch/manju/tools/manju/capture-hair-calibrated.py /private/hair.mp4 /private/hair-cameras.json /private/r76-view --expected-audit /private/r76-audit --variant observed67
python scratch/manju/tools/manju/measure-fringe-form.py /private/hair-cameras.json /private/r75-view /private/r76-view
```

## Continuous, opaque surface-attached pigment (R77)

R76 now has physically coherent fixed hair, but its old 40 non-indexed
pigment glint meshes have visible disconnected sharp triangular highlights
and 228 genuine strict nonadjacent internal triangle crossings in aggregate.
This is a distinct decoration issue, not a reason to change the audited
73 physical hair meshes, their roots, the head/eye/ear face, clothing or poses.
Use the actual prior ordinary standard asset and its real physical parent
meshes to formulate the replacement. The reusable object-space primitive
`base/neutral-study/continuous-pigment.mjs` clips a brush on the real indexed
parent triangles, using actual position, normal, UV and color attributes.
It interpolates parent attributes and signed clipping fields over shared
triangle edges, normalizes a continuous interpolated surface normal and
applies a bounded .0015 H outward displacement. Shared clipped vertices are
welded; actual indexed triangle fans have a center with a fixed linear RGB
color interpolation from parent color toward the brush color. The two
actual raster footprints and whole-color geometry remain opaque, requiring
no texture, image, alpha, lighting trick, pose condition or camera-facing
plane. The Manju-specific brush band, hue and taper are **role parameters**
in `scratch/manju/continuous-glint.mjs`, not generic assumptions about
anime characters. The generic API has finite/valid indexed-input checks,
non-coplanar shared-edge fixture and malformed input tests; its main-branch
integration remains separate from this role until a second actual role
reproduces the attachment and real geometry evidence.

The first selected structural `smooth` variant replaces the 40 old sharp
patches with the true new 40 continuous clipped areas, but its actual
visible contrast is too faint relative to the source. Make one color-only
refinement, `satin` (edge taper .0045/.0045/.16 and center strength 1 instead
of .009/.009/.24 and .85). All 40 new **true geometry and per-triangle
indices** are bit-identical between those two variants; all 40 fixed RGB
arrays change. The four real same-camera source/old/new/off views are
rendered from the unchanged ordinary R76 standard GLB with its exact actual
physical parent geometry, not the role generator. The old standard render
matches the earlier role render in the same local crop within RGB MAE .78.
With no pigment as a controlled render, area of the visibly brighter
contribution (>3 max-channel RGB) averages 1,476.75→1,194.25 pixels
old→selected satin, and mean actual brightening 33.2116→24.1620 RGB. Individual
visible areas 1523/1516/1409/1459→1195/1171/1102/1309; the first softer
variant's corresponding mean brightness is about 19. These are objective
visible material-contribution diagnostics using the unchanged actual asset,
**not source color segmentation error**. The selected fixed satin brush
looks more like softer horizontal light strips than the old polygonal
arrows, though actual frame 198 is still comparatively faint, frame 42
lacks some original clustered rhythm, and the source horizontal streak
shape/whole hairstyle are not matched. Do not repeatedly change color
strength in this already bounded study.

The actual integrated selected role geometry was checked against the
prototype built on the real prior standard asset, with maximum delta 0
for all 40 actual pigment POSITION and COLOR_0 arrays, exact indices.
The single actual ordinary standard GLB is 8,415,420 B, SHA256
`eed483c54f8e5a1e242eaedd43de8cf9ef3a5d0a890d6032ed4a0a3e18f8bddc`.
Forty actual glint nodes receive indexed geometry and RGB, raising standard
attribute/index key count 1,195→1,275; all other physical/derived/non-glint
P/I/normal/UV/color, materials, semantic labels, 241 node transforms and
56 actual animation streams remain exactly as in R76. No actual physical
shape changed: 73 hair solids, 16,952-triangle head, 13 garments and preserved
head/garment/pose contact results are unchanged because their geometry and
binding are exactly the same. Parent physical neutral receipt 74-ordered
meshes, 1,400,619 B, SHA `25045096010266550861a4c890474b59fa2e89ad7f6c180f50a9e241d022f7d4`.

Actual standard readback and independently measured physical parent
triangle distances show 40 old decorations 828 triangles/228 strict
internal crossings → 40 new decorations 1,348 vertices/1,764 triangles,
no orphan vertex and zero degenerate or strictly intersecting triangles
on each piece. Recheck after deliberately converting every new triangle to
three independent indices (fully split triangle soup) still yields zero,
so the reduction is not merely the shared-edge-index exemption of the
intersection test. The maximum true nearest-parent-surface distance is
.001500025057 H; no vertex farther than .005 H, minimum actual new triangle
area 8.299314e−11 H². The new P/I receipt (40 named meshes, 38,632 B) is
`ccee23e70a79eeefae47c5efc867dff4f42c92652e0b64223612c3e9b5da4182`, and
actual COLOR_0 ordered little-endian f4 bytes (16,176 B) SHA
`c78b7d2df904e23c1e6abb77ad34b656e0686c7a82c62403e022ac6ed82076d6`.
All forty real exported materials have opaque unlit vertex RGB without
alpha or texture. The true replacement plates are individually clear in
the declared strict test; this is **not** proof of zero crossings among all
separate decoration pieces and other skin/hair/clothing, nor continuous
motion or coplanar clearance.

Final direct ordinary GLTFLoader verification uses the existing actual
exported 40 meshes, no additions or replacement at render time. It asserts
that the imported physical receipt, actual present pigment P/I and RGB
streams still match the selected independent prototype. In the four actual
shared calibrated views at frames 0, 18, 42 and 198, every final directly
loaded PNG is byte-for-byte identical to the selected actual old-asset
satin preview, per-frame RGB MAE exactly 0. In this localized RGB surface
change, no repeated full-turntable export is required. It remains a fixed
3D, opaque pigment result, not a view-conditioned texture/image solution.

```sh
node scratch/manju/tools/manju/check-continuous-pigment.mjs
node scratch/manju/tools/manju/make-glint-candidate.mjs /private/r76-portable/semantic-rig.glb /private/r77-satin-prototype.json satin
STUDY_GLINT_STYLE=satin node scratch/manju/tools/manju/build-glint-preview.mjs
python scratch/manju/tools/manju/capture-glint-preview.py /private/r76-portable/semantic-rig.glb /private/r77-satin-prototype.json /private/hair-cameras.json /private/r76-view /private/r77-preview
node scratch/manju/tools/manju/check-layered-hair.mjs /private/r77-audit --fringe=observed67 --fringe-flow=groom-safe --crown-form=observed75 --fringe-taper=shifted --glint-study=satin --eye-faceted --eye-ink --ear-lobe=rim --ear-ink-topology --cheek-fit --jaw-fit
node scratch/manju/tools/manju/export-semantic-morph.mjs /private/r77-portable --ear-retopo --face-balanced --eye-sculpt --eye-faceted --eye-ink --ear-lobe=rim --ear-ink-topology --layered-hair --fringe=observed67 --fringe-flow=groom-safe --crown-form=observed75 --fringe-taper=shifted --glint-study=satin --cheek-fit --jaw-fit --neck-tone=short --jaw-ink
python scratch/manju/tools/manju/check-observed-portable.py /private/r77-portable/semantic-rig.glb /private/r77-audit /private/r77-portable/portable-exact.json
python scratch/manju/tools/manju/check-continuous-glint.py /private/r76-portable/semantic-rig.glb /private/r77-portable/semantic-rig.glb /private/r76-audit /private/r77-audit /private/r77-portable/glint-full-check.json
python scratch/manju/tools/manju/capture-glint-preview.py /private/r77-portable/semantic-rig.glb /private/r77-satin-prototype.json /private/hair-cameras.json /private/r76-view /private/r77-final --final --preview-render /private/r77-preview
```

### Rejected R86 independent right posterior curtain (technical evidence only)

A new isolated 81-point/64-quad low cage, two actual Catmull subdivision
levels and a 2,178-point/4,352-triangle closed outer curtain were tested
against real retained surfaces. The initial thin shell failed (12 strict
self and 18 actual other-ribbon crossings). Matching the outer and reversed
inner triangle diagonals and adding true triangle-midpoint physical-support
checks corrected the independent sheet to zero strict self/cross-piece
pairs with the full remaining assembly. However older four proximal pieces
were actually truncated and closed: the whole selected physical domain
8205→3953 contains 364 real **new** cut-cap contacts, even as 4616 old
contact IDs disappear and 3589 existing mapped IDs remain. Old head contact
54 stays unchanged; zero new sheet/head/cloth pair is not a global clearance
certificate.

The actual ordinary-loader six-angle source/old/experimental visual
comparison rejected this as a character shape. The abrupt horizontal cap
transition exposes more upper pink layer and the independent sheet appears
as an awkward plate. Common visible side outer silhouette MAE regressed on
three fit views (9.66→14.77, 12.57→20.37, 7.46→13.95 pixels) and a fully
measurable held view (6.75→14.80 pixels). More dark lower pixels do not mean
a better coherent character shape. The role remains R85 unchanged; the
lesson is to design natural shared root/outer-layer topology from the
start, not attach a separate external sheet to crudely severed existing
intersecting ribbons. The experiment has no official GLB/source promotion.
