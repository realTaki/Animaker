# Mature-anime hair inverse modeling: negative results and next observation gate

Private known-3D technical study of a single source identity, two side-lock
parts and one main cap/fringe island. This note contains only independent
method descriptions and aggregate metrics, not original game geometry,
textures, images, source coordinates, fitted parameters, or hidden depth.
The results do not establish generalization to an original character.

## 1. Bifurcation hypothesis: rejected

A single connected cross-section projects to one interval; this cannot
exactly describe a verified isolated silhouette with separated runs at a
fixed height. In actual level masks, the first side-lock had two
3-height confirmed gap intervals; second lock had only 2 consecutive
and was not forced into a branch. First lock experiment froze the
26-control cardinal/row baseline. Both connected-tail and branched-tail
arms added 12 active controls. Branch mesh used a shared trunk ring and
two topological loops with separate tips, not floating extra tubes.
Same signed scanline positive/negative fit objective and observed
elevated validation, ≤756 triangles. Source geometry read only after
candidate freeze. Held8 cameras were used in earlier research;
here they are explicitly **retrospective**, not new confirmation.

| Candidate | V/T | Validation IoU | Held8 IoU | Held tail IoU | 3D symmetric RMS/H | Held depth MAE/H |
|---|---:|---:|---:|---:|---:|---:|
| Row baseline | 385/756 | .81285 | .80716 | .69141 | .016742 | .019536 |
| Connected tail | 385/756 | .82672 | .82209 | .71948 | .015644 | .017677 |
| Two-tip branch | 382/750 | .81481 | .80810 | .68433 | .015074 | .017474 |

H is mask-inferred source-part height. Branch is connected, Euler1, one
12-edge root boundary, no degenerate/nonmanifold/inconsistent oriented
shared edges; nevertheless fails conservative section-separation gate
(5/100 sampled rows >.003H potential axis overlap, max .00566H).
Branch fails validation improvement and actually worsens tail IoU.
Connected refinement misses held preregistered +.02 IoU and −10% RMS.
Keep verified baseline. No extra reserved holdout consumed, no retuning.
Frozen candidate receipt SHA256:
29974f5b514ebd72afebe85d81c25ba8cad6820592c978bf933b2db4f8c8f03b
Retrospective receipt:
8f97ed1ca96360e5255686990197dafd3ff33b7a60b8a25d9125955848042c4a

## 2. Open-disk cap/fringe domain hypothesis: rejected

Actual main cap/fringe source island 1,702T, 1,164 raw vertex indices,
862 exact-position diagnostic vertices, 2,563 edges, 20 open boundary
edges, Euler1, no nonmanifold edge. Raw mesh-index seam graph has 16
components but positional graph is one connected open disk; this does
NOT establish separately modeled fringe strands.

Initial isolated front mask 96,783 occupied pixels, 12,258 interior
hole pixels; +45° has 5,072 hole pixels. Negative opening is real but
not a complete solid-volume target. Fit six level isolated masks,
validation (+45,-25),(-90,+25), using only camera and masks, single-sided
raster. Two independent editable radial disk model classes with equal
16 active controls and 865V/1,680T; fixed hem angle plus radial Fourier
variation versus variable azimuthal lower hem. Same optimizer/loss
including source-hole false-fill, same mask-only initializer, both
360 evaluation calls maximum, same mesh topology. Both were valid
one-boundary disks.

| Candidate | Validation IoU | Mean validation source-hole false fill | Held11 IoU | 3D RMS/H | Held depth MAE/H |
|---|---:|---:|---:|---:|---:|
| Fixed hem | .71290 | .91794 | .81609 | .05788 | .07487 |
| Variable hem | .70536 | .85001 | .81749 | .06287 | .08109 |

Both fill 99.9947% of meaningful held source-hole pixels. Variable
boundary fails validation and held gates (+.00139 IoU, +8.6% RMS
worse), despite a superficially respectable whole-mask score. The
original 11 calibrated camera angles are known from other work, but
this actual isolated cap held mask/depth set was generated only after
both candidates froze. Extra reserved new six angles were not consumed.

Posterior true-source geometry check at each already selected
(mask-inferred) cage center, 60×96 polar/azimuth ray grid, repeated
triangle-edge hit depths clustered:
- 1,096/3,845 (28.50%) and 1,133/3,810 (29.74%) source-hit directions
  have multiple distinct positive surface intersections.
- 13/96 and 15/96 azimuths have at least two consecutive missing
  polar samples before the last occupied angular sample.
- 20.00%/20.21% original geometric triangle area oriented radially
  inward relative to these respective centers.

A single-valued radial graph cannot reproduce multiple layers at
these centers; the source's global disk topology itself is not the
failure. This is not proof no other center or parameterization could
work; both fits stopped at their optimizer budget, so optimizer
limitations also remain plausible. Do not copy the source or fit a
new center using hidden evaluation geometry.

Frozen candidate receipt:
55dcad82c72e1fb95b22edbb9b9bc1ad9bc1ca3760519a87a8eb7105cf486dbb
Held-isolation receipt:
d8cd675fb9b397978e4673e7c407c1c66beed9e929f4d828dde7ac360cbb24ef
Held aggregate result:
316e01b40b54b736b1ee78638b0c5aa80218281b0c14fef1ab49eaeb4a5f7ac1

## 3. Observation feasibility: true boundary vs apparent contour

Posterior technical census on the same eight already observed cameras.
Of 20 original physical open edges, sample 21 events per edge (420 total,
including duplicate shared endpoints; NOT 420 independent landmarks).
86 visible events across 6 edges occur in ≥2 yaw-separated (30°) views.
82 events across 5 edges lie on the hole rim in two such views;
76 events across those 5 edges also have ≥2 pitch-separated (15°)
visible observations. Stable physical rim correspondence is thus
available for a small local part, NOT the whole cap.

Proximity of observed interior hole-rim pixels (2.5 px tolerance)
to visible true open boundary vs apparent front/back orientation edges:
front 27.53% vs 73.97%; yaw +45 30.21% vs 81.28%; yaw -45 42.11% vs
70.26%; (+45,-25) 29.06% vs 77.72%. Categories overlap; depth and sampling
make these approximate. A view-dependent apparent contour is NOT a
fixed cross-view 3D seam. Do not equate silhouette pixel positions at
different angles. No new fitting or source landmark coordinates exported.
Aggregate observability receipt:
f1be18fecf5489da3a51b85a08fd6988215e27562814af9427a503f4284df625

## 4. Next falsifiable research direction (proposal, not implemented)

Use a low-control piecewise parametric surface atlas (e.g. crown/back
patch, two lateral/front hem patches) joined into one editable open
disk with shared seam control nodes and continuous tangents. Allow
local folds relative to global radial rays instead of enforcing a
single-valued radial shell. Bound total active controls and final
triangles to matched budgets; never infer separate strand identities
from UV/index seams. Start from independent coarse geometry and only
observed masks/cameras, not original source vertex samples.

Before running a new fit, verify fixed visible 2D boundary/landmark
correspondences exist across nonparallel calibrated views and mark
observations as true material boundary, stable physical feature, or
view-dependent apparent silhouette. Existing oracle census has only five
true open edges reliably constrained at the hole; more useful evidence
would be calibrated underside/oblique pitch views or manually verified
surface landmarks for omitted boundary/undercut regions. A genuine
known-source isolated rim-wireframe observation is a richer private
oracle, not data ordinarily available from generated art. In ordinary
image/video workflow use tracked human/AI-annotated visible anchors
with uncertainty; never give synthetic view labels the status of exact
3D camera truth. Do not force hidden edge or depth evidence.

If authorized observations pass an explicit availability/distribution
gate, compare matched-control, matched-face atlas and radial model using
the same mask+stable-landmark observations; then compare atlas mask-only
against atlas+landmarks to separate geometric class from extra information.
Freeze candidate and model choice on observed validation only. Report
actual visible hole false-fill and boundary errors, held per-view IoU,
3D normalized surface distance where allowed, topology and intersection
checks. Require meaningful improvements on both opening and geometry,
not whole IoU alone. No new fit or claim of artist-ready cap yet.
