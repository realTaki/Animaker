# Private known-3D experiments: aggregate receipts

One existing source identity; two original side-lock components. These are
technical measurements, not artist acceptance of a complete head or hair.
The manifest stores hashes of private provenance, protocols and receipts,
without original mesh, rendered source image, per-vertex data, fitted
character coefficients, depth, material, textures or normals.

## A. Authored normal field matters, independent of triangle count

Source head/hair subset 4,190V/5,633T; hair three geometry islands 2,073T.
Six-camera matte diagnostic changes only authored corner normals versus
naïve per-index area-weighted geometric normals. Geometry, silhouette,
depth and visible triangle IDs bit-identical across comparisons.
Hair 6,219 corners: median angular difference 11.03°, 95th percentile
41.95°, 2,259/6,219 >15°. Authored normals reduced interior mean absolute
grayscale Laplacian 15.9–40.9% across these cameras. This quantifies
shading roughness; not a geometry/texture improvement or normal-field copy.

## B. Initial inverse fit: negative against strong initializer

Both side-lock fitting candidates used the same 26-control independent
spline architecture, 385V/756T. Eight observed calibrated masks, equal
96 scalar support observations per view where visible, comparing whole
silhouette vs 3 height bands (root/mid/tip) with actual visible labels.
Separate amodal-local oracle had extra information, not ordinary
visibility. Original 9 held cameras sealed until controls froze.

| Component | Cardinal init held9 IoU | Global | Visible-local | Amodal oracle |
|---|---:|---:|---:|---:|
| side-lock 1 | .72708 | .27101 | .67064 | .66388 |
| side-lock 2 | .72483 | .33940 | .66365 | .65943 |

Local observations recover some failed global optimizer behavior but
do NOT beat the simple mask-only cardinal initializer. Preserve this
negative result. Do not imply more controls/faces necessarily improve fit.

## C. Dense row-conditioned fit: controlled component improvement

Revised procedure: fit 6 horizontal observed masks; 43 normalized
height rows, 2 horizontal min/max supports per valid row/view.
26 editable B-spline center/width/thickness/twist controls, same
385V/756T budget, robust least squares, weak initializer and smooth-twist
priors, analytic Jacobian finite-difference gate, max 80 evaluations.
Select blend {0,.25,.5,.75,1} solely on two previously observed
elevated validation masks, retaining initializer unless mean validation
mask IoU gains ≥0.01. No source coordinate, fitted source parameter or
true held depth accessed during inverse fit.

Eight new separately sealed held camera pairs (yaw,elev):
(15,20),(-15,-20),(75,-15),(-75,15),(135,20),(-135,-20),(165,-10),(-165,10).
The earlier held9 had already informed the revised model design and is
retrospective, NOT independent confirmation.

| Component | Model | Held8 silhouette IoU ↑ | Symmetric sampled RMS/H ↓ | Held depth MAE/H ↓ |
|---|---|---:|---:|---:|
| side-lock1, source215T | cardinal initializer | .71032 | .02429 | .02950 |
| | global | .28402 | .05459 | .05868 |
| | visible 3 bands | .65886 | .03571 | .03664 |
| | amodal 3-band oracle | .65492 | .03518 | .03618 |
| | dense row correction | **.80716** | **.01674** | **.01954** |
| side-lock2, source156T | cardinal initializer | .73876 | .02155 | .02305 |
| | global | .34848 | .05137 | .04334 |
| | visible 3 bands | .65226 | .03254 | .03134 |
| | amodal 3-band oracle | .64531 | .03248 | .03183 |
| | dense row correction | **.78898** | **.01734** | **.01844** |

H = height inferred only from fit cardinal silhouettes.
Symmetric 3D RMS uses 10k area-weighted samples each source/candidate;
no post-hoc alignment. Held depth MAE is on shared visible pixels,
therefore interpret jointly with silhouette IoU. Both pass preregistered
≥10% relative RMS reduction, ≥0.02 held8 IoU increase:
RMS -31.1%/-19.5%, IoU +.09684/+.05022.
Both accepted full correction using only validation; 20/38 evaluations,
.038/.067s CPU optimizer time (not full acquisition/render/val time).
Independent clean role-free API reproduced exact frame, validation,
and held8 mask IoU.

Unsolved topology: 73/258 and 25/258 sampled source rows show multiple
runs. A linear projection of a connected section is an interval.
Hence under complete isolated fixed-height opaque projection, two
separated positive runs with a known empty gap cannot be represented
by any one-connected-section model, regardless of polygon count.
Open or occluded surfaces and uncertain AI images weaken the premise;
unknown rays are not negative evidence. Conservative strip-union
heuristic detected unsupported single section for first lock (3
consecutive heights), second inconclusive (2). Independently generated
synthetic connected and forked controls gave 0 and 16 consecutive
confirmed heights; unknown occlusion and one-view conflict controls
0 false positives. No validated branch-aware real haircut yet.

## D. EyeStar isolated observation receipt (not a fit result)

Part4 actual source 32T per world-X instance. 640² common framing;
11 fit views (5 primary,6 sensitivity) and unchanged 11 held cameras;
all other surfaces hidden. Input fit masks/RGB isolated with original
single-sided winding; original mesh, depth and IDs only eval. At yaw
±90 opposite instance empty; both empty yaw ±112.5 and ±157.5.
Treat empty-view false positives separately, not as automatic perfect
geometry IoU. Part isolation is an oracle unavailable in ordinary
unknown photos. No candidate result yet claimed by this receipt.

These support model-class selection, visibility-aware control fitting,
and held evaluation with geometry fixed. Not acceptance of the
swordswoman/Pilot/student independent examination set.
