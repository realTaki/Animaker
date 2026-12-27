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

    python tools/manju/fit-neck-vertices.py reference/manju/head-neck-coarse-seed.json /private/bare.mp4 /private/fit/fit-report.json /private/direct --evals 20
    node tools/manju/export-refinement-inputs.mjs /private/refine-input
    python tools/manju/refine-upper-vertices.py /private/refine-input /private/refine-output
    node tools/manju/check-direct.mjs
    node tools/manju/export-direct.mjs /private/assets
    node tools/manju/build-calibrated.mjs
    python tools/manju/capture-direct.py /private/bare.mp4 /private/fit/fit-report.json /private/direct-preview

The source clip, original frame pixels and private comparison images are
not part of this repository.
