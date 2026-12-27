# Q1/e2: new known-camera replication of an exploratory abstention rule

## Question

Does camera-fit sensitivity to removing a whole semantic feature region help
reject harmful corrections when marker tracks are inconsistent with a common
rigid rest shape, even if marker and silhouette image validation both
improve? Q1/e1 exposed one such false acceptance. Its post-hoc
leave-region sensitivity and spline-knot saturation signals motivated, but
did not validate, this **new** predeclared experiment.

## Frozen design

- Four independent RNG seeds (104729, 130363, 170141, 196613) create new
  differently shaped asymmetric indexed solids, new true camera jitters,
  marker-slide choices, and image noise. Exact independently parsed standard
  GLB geometry counts were 926/1,848, 1,202/2,400, 1,014/2,024, and
  1,102/2,200 vertices/triangles, all one closed Euler-2 surface with
  every edge incident to two faces. These are wholly original controlled
  shapes, not role or third-party assets.
- Per shape: 72 known upright orthographic views, 48 actual piecewise-triangle
  physical marker sites across four regions, exact pixel-center rasterized
  indexed masks and actual foreground-depth marker visibility. Three marker
  conditions: rigid; one sliding region; three coherently sliding regions.
  The underlying source geometry, actual camera and masks remain identical
  within each shape. Marker visibility and correspondences can change,
  so the number of observations may differ between marker conditions.
- New fixed angle roster: 32 training, 12 validation, 12 logically held test
  and 16 guards. Camera-fit vs independent marker identities are set by
  region/station before solving. The optimizer and both selection rules use
  only masked training/validation observations; the full source arrays exist,
  but test metrics and true yaw comparison are computed only after the
  choices freeze. The truth file is not read by the selector.
- In all cases use the byte-identical e1 feature solver: shared unknown rest
  XYZ, robust sector-balanced variable projection and seven smooth periodic
  yaw-control knots bounded to ±8 degrees. This is a knot bound, not a
  guaranteed bound on the interpolated curve. The original image gate is
  unchanged: improvement of excluded validation marker mean and median
  ≥0.05 px, fitting-marker mean not worse >0.10 px, independent validation
  silhouette mean not worse >0.15 px overall or >0.35 px per macro-row region,
  and no newly empty support rows. The held contour support is built from
  training source masks, not a role mesh.
- **New exploratory abstention**, fixed before generating any new data:
  even if original gates pass, decline if the largest pointwise difference
  in recovered yaw among TRAIN-only refits removing any one whole camera-
  marker region exceeds 4.0 degrees, there are at least two spline-control
  knots with absolute value ≥7.99 degrees, or multi-region refitting is
  unsupported. Abstention preserves the prior; it does not certify the prior.
  The 4-degree criterion was inspired by the earlier, separate e1 result;
  neither a theoretical bound nor a universal calibrated threshold.

The preregister was frozen **before new geometry generation**, and the source
freeze contained exact new observations and masks. All twelve validation
decisions for both gates were frozen **before test evaluation**. The original
e1 trial remains unchanged. No post-test threshold adjustment or selection.

## Actual logically held test result

True angular MAE in degrees, on 12 reserved test cameras for each case.
The same proposal is tested under both the original image gate and the
additional abstention rule. A proposal is classified beneficial if it lowers
true held yaw MAE over nominal by more than 0.05 degrees, harmful if it
increases it by more than 0.05, otherwise neutral.

| Seed | Marker condition | Nominal yaw MAE | Fitted yaw MAE | Original gate | Extended |
| --- | --- | ---: | ---: | --- | --- |
| 104729 | rigid | 2.566 | 0.281 | accept | accept |
| 104729 | one sliding region | 2.566 | 1.445 | accept | accept |
| 104729 | three sliding regions | 2.566 | 2.028 | accept | abstain |
| 130363 | rigid | 1.436 | 0.125 | accept | accept |
| 130363 | one sliding region | 1.436 | 0.807 | accept | abstain |
| 130363 | three sliding regions | 1.436 | 3.607 | **harmful accept** | abstain |
| 170141 | rigid | 0.955 | 0.143 | accept | accept |
| 170141 | one sliding region | 0.955 | 0.530 | accept | accept |
| 170141 | three sliding regions | 0.955 | 4.882 | **harmful accept** | abstain |
| 196613 | rigid | 1.705 | 0.145 | accept | accept |
| 196613 | one sliding region | 1.705 | 0.653 | accept | accept |
| 196613 | three sliding regions | 1.705 | 3.538 | **harmful accept** | abstain |

| Metric | Original image gates | Extended gate |
| --- | ---: | ---: |
| Accepted proposals / coverage | 12/12 (100%) | 7/12 (58.3%) |
| Harmful false accepts | 3 | 0 |
| Beneficial false rejects | 0 | 2 |
| Chosen true yaw MAE, all 12 cases | 1.5153° | 0.9516° |
| True yaw MAE of calibrated cases only | 1.5153° (12) | 0.4744° (7) |
| Nominal yaw MAE on that selected subset | 1.6656° (12) | 1.6983° (7) |

There are **nine beneficial proposals and three harmful proposals**, no neutral
ones. The nominal prior-only MAE across all twelve cases is 1.6656 degrees.
The extended rule accepted all four rigid cases (mean true MAE 0.1734 degrees)
and three of four one-region cases. It accepted none of the four three-region
cases, even though one of those proposals actually gave a modest improvement.
The other missed benefit was a one-region case. Those conservative abstentions
are real errors in benefit coverage, not successes mislabeled as detection.

This small replication supports a risk/coverage tradeoff: the exploratory
additional gate blocked the three harmful corrections accepted by image
consistency alone, lowering the overall chosen-camera angular error but
sacrificing two beneficial corrections. The conditional calibrated-only result
uses only the selected seven cases; it must not be confused with all-case
error. The four geometry seeds are the independent shape families for this
experiment; the three drift conditions per seed share shape, camera and masks,
so twelve conditions cannot be interpreted as twelve independent source
populations or as an estimated universal false-accept probability.

Preserve both favorable and unfavorable outcomes; do not claim that all
inconsistent source landmarks are detected or that a 4-degree threshold is
appropriate for anime source videos. This is a limited known-geometry,
upright-orthographic fixture test of abstention under controlled feature
identity drift. Unknown-shape source videos, arbitrary camera models,
occlusions, and geometry/art acceptance require their own evidence. No role
calibration was changed.

## Reproduction

The independent source generator, byte-identical common feature/support solver,
validation selector and held evaluator are archived with the experiment.
Run the four original seeded geometries from the preregister, freeze their
source manifests, run TRAIN/VALIDATION selection, then evaluate TEST against the
known camera file. Preserve the original and extended decisions, complete
per-case summaries, masks/shape hashes, and actual triangle/visibility
receipts. Do not modify the preregister after the data are generated.
