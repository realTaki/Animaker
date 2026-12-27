# Direct low mesh sculpture and second-level detail

This checkpoint is independent of the earlier procedural shape generator.
A role owns explicit vertex data and stable semantic rings. The original
coarse lower head/neck has 433 vertices and 432 faces; the crown is closed
and only the 24-edge basal neck boundary is open. The generic Catmull-Clark
routine produces 1,729 vertices in level 1 and 6,865 vertices in level 2,
without role-specific code. The refined skin uses 13,632 triangles.

The actual 433-vertex role cage (head-neck-coarse-seed.json) is the starting
asset. Six semantic lower rings, with 114 symmetric editable XYZ degrees
of freedom, are directly sculpted into head-neck-direct.json. The camera
solution is frozen to the earlier jointly estimated physical tilt, scale,
yaw and framing. The jaw is rigid with the head; the remaining neck blends
physically to the stationary shoulders. Raw frames remain unrotated in the
fit. Only the visible lower skin contour is measured; collar-hidden rows are
not forced to match.

| Actual WebGL lower skin edge MAE / H | Before | After |
| --- | ---: | ---: |
| Five fitting views, final refined mesh | 2.714% | 1.175% |
| Three held-out views, final refined mesh | 2.144% | 1.085% |

With fixed cameras and common geometry, the first coarse direct edit
improved the jaw and neck root. At subdivision level two, the crown acquired
a point and the small nasal contour was overly smoothed. The second stage
sculpts the upper surface toward previously checked multi-view geometry,
preserving the lower experiment: more than 2,700 lower-neck vertices are
unchanged (asserted), while the actual crown and nose contours are restored.
The explicit refined-position array is little-endian float32 stored as a
textual base64 asset; no reference images or generator instructions are
needed to edit or consume those XYZ coordinates. Standard OBJ/GLB export
is available. An independent GLTFLoader re-read both assets and the refined
vertex arrays and indices matched exactly, with the same topology hash and
different geometry hashes.

Old and sculpt states remain named separately. The default R7 still has
its original geometry hashes. All three silhouette comparisons are from
real WebGL. The ear and lip/eye surface anchors are reapplied to the explicit
modified skin through fixed anatomical-axis intersection: both ears retain
embedded roots and visible surfaces, and the face-feature surface clearance
tests pass. No camera affects that reattachment.

Remaining differences include back neck shape, jaw tilt, ear concha relief,
eye expression and the original hairstyle. The three held-out views are not
statistically independent source sequences. The generated source's
cross-view consistency is unknown. A dense high-confidence sampling of the
turn, robust shared calibration and independent angular holdouts are the
next experiment rather than a claim of identity.

## Reproduce

    python scratch/manju/tools/manju/fit-neck-vertices.py scratch/manju/head-neck-coarse-seed.json /private/bare.mp4 /private/fit/fit-report.json /private/direct --evals 20
    node scratch/manju/tools/manju/export-refinement-inputs.mjs /private/refine-input
    python scratch/manju/tools/manju/refine-upper-vertices.py /private/refine-input /private/refine-output
    node scratch/manju/tools/manju/check-direct.mjs
    node scratch/manju/tools/manju/export-direct.mjs /private/assets
    node scratch/manju/tools/manju/build-calibrated.mjs
    python scratch/manju/tools/manju/capture-direct.py /private/bare.mp4 /private/fit/fit-report.json /private/direct-preview

The source clip, original frame pixels and private comparison images are
not part of this repository.

## Dense angles and independent contour validation

A dense video experiment preserves the direct authored L2 geometry as
baseline, fixes the previously estimated common physical tilt and scale,
and estimates only the camera yaw and framing inside bounded temporal
segments. The source video is an AI-generated observation, not evidence of
a single consistent 3D ground truth. From 240 frames, 123 were candidates,
116 accepted the camera checks and 7 were rejected. A discontinuous section
is omitted. There are 23 occupied 10-degree angle bins, not perfect 360°
coverage (e.g. +10° through +70° are not sufficiently observed). Select 32
representative observations: 22 in 15 training bins, 10 in 8 disjoint
held-out bins. Adjacent duplicates do not inflate angle weight. No unobserved
source is synthesized or mirrored. The separate hair clip is not used in
the contour fit because its head pose cannot yet be cross-calibrated
reliably.

Six low-ring controls directly sculpt the existing L2 surface. Deltas are
propagated via the sparse Catmull-Clark linear map and restricted to the
lower skin surface, dying out before the eyes. No changes to structure,
view-dependent reshaping or image warping. The source image and the
actual rendered visible skin are compared in identical frozen camera
framing. Equal-angle-bin-weighted actual PNG lower edge MAE:

| Evaluation (only visible lower skin) | Original direct mesh | Dense edit |
|---|---:|---:|
| 22 fitting views (15 bins) | 3.141% H | 2.773% H |
| 10 withheld views (8 bins) | 3.479% H | 3.039% H |

Analytical mesh envelope agreement, a distinct metric, improves on fit
(2.808% to 2.521% H) and held-out (3.062% to 2.735% H). A few individual views
are worse, particularly around one side, and posterior jaw/neck residuals
remain large. This is modest lower surface improvement, not matching the
identity, upper features or hair. The optional dense state retains the
updated coarse control cage and explicit authored refined coordinates.
The three other states are unchanged.

## Constrained surface tangent relaxation

On the original direct L2 CAD-like mesh (not a new topology), a tangential
smoothing step preserves the actual original surface by nearest-triangle
reprojection. Locked vertices are the semantic landmarks, boundaries, high
curvature sites and supporting silhouette edges of eight observed views.
Of 6,865 vertices, 1,489 are locked, 5,376 can move. Two accepted steps:
5th percentile minimum triangle angle 13.656° to 13.781°, triangles below
10° 246 to 235 (15 recovered, four new low-angle), 95th percentile aspect
4.102 to 4.070; area CV slightly worse 0.41118 to 0.41341. Zero new
degenerate or flipped faces, zero non-manifold edges, only 96 expected
open neck-base edges. Analytical tested silhouettes did not move; actual
rendered skin envelope mean moved about 0.0033% H over 8 cameras, maximum
two pixels (0.554% H). Maximum vertex movement 0.00408 H. It is a modest
optional mesh-quality operation, not improvement of facial resemblance.

The opaque topology viewer uses real depth testing and no back-side
feature overlays, showing the actual 408 quads and 24 crown triangles at
L0, 1,704 quads at L1 and 13,632 triangles at L2. The relaxation viewer
highlights real identical triangle indices, showing which skinny faces
recover and which remain. The horizontal cage does not provide genuine
semantic eye or lip edge loops or orbital holes; a future facial local
topology experiment is distinct from this calibrated lower-surface edit.

## Reproduce dense and optional relaxation checks

Python requires NumPy, SciPy, Pillow, Playwright and a working local
Chromium; the input decoder requires FFmpeg. Set CHROMIUM_PATH for an
explicit Chromium binary if the Playwright default is not installed.
All outputs below are local/private, not source media in Git.

    node scratch/manju/tools/manju/export-direct.mjs /private/assets
    python scratch/manju/tools/manju/calibrate-dense.py /private/assets/sculpt-skin.obj /private/bare.mp4 /private/fit/fit-report.json /private/dense-camera
    python scratch/manju/tools/manju/fit-dense-neck.py scratch/manju/head-neck-direct.json /private/assets/sculpt-vertices.f32 /private/bare.mp4 /private/dense-camera/dense-cameras.json /private/dense-fit --evals 18
    python scratch/manju/tools/manju/relax-direct.py /private/assets/sculpt-skin.obj scratch/manju/head-neck-direct.json /private/fit/fit-report.json /private/relax
    python -B -m unittest discover -s base/fitting -p 'test_*.py'
    node scratch/manju/tools/manju/check-direct.mjs
    node scratch/manju/tools/manju/build-calibrated.mjs
    python scratch/manju/tools/manju/capture-dense.py /private/bare.mp4 /private/dense-camera/dense-cameras.json /private/dense-preview
    python scratch/manju/tools/manju/capture-relax.py /private/fit/fit-report.json /private/relax-preview
    node scratch/manju/tools/manju/build-topology.mjs
    python scratch/manju/tools/manju/capture-topology.py /private/topology-preview

The packed mesh coordinate assets in this repo are the tested results;
local reruns emit separate consumable arrays. No source pixels, video or
reference artwork are committed.
