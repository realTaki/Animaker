# Testing surface observability

A single front-visible 2.5D chart with a fixed parameter model can fit outer
silhouette support and still infer incorrect interior depth or omit
unobserved rear-facing surface. Use the following controlled experiment to isolate those observability limits.

## Shape/observability experiment

1. **Freeze the observation and evaluation split.** Record common camera
   matrices/scale/image origin and true allowed component identities.
   Use calibrated scale and yaw. Separate real
   visible observations from isolated-component oracle observations;
   record truly missing/occluded regions. Use separate known-geometry
   exercises from design/exam images. Fit using designated training observations.
2. Construct an independent finite front-domain mesh, chosen component
   primitive and explicit small parameter family. A front-coordinate graph covers a single open surface. Record topology,
   shape assumptions, parameter bounds and initial guesses. Use the
   same vertex/index topology across competing families whenever possible.
3. With registered horizontal orthographic yaw, intersect the actual
   candidate planar-XY triangles with image scanlines. At each segment
   endpoint evaluate depth by the actual candidate triangle's barycentric
   interpolation. Project the endpoints. Keep only triangle portions
   facing the given camera (in an x-monotone graph this is positive
   projected x derivative). Compare the union's visible horizontal
   extent with observed nonempty silhouette intervals. Treat unseen boundaries and backfaces as unknown. Penalize
   an observed row with no visible candidate, preserve actual row support
   counts, and test the actual exported triangle mesh separately.
4. **Discriminating ablation:** compare the same parameter family on the
   same fit views with and without independently identified *interior*
   2D feature correspondences. Use calibrated 2D reprojection of source
   barycentric positions for the candidate; marker IDs must refer to the
   same physical surface. Identify neighboring optical-layer features separately. When using a known 3D
   renderer to create synthetic markers, only the quantized visible
   pixel centers and IDs may enter the estimator; true depth/geometry
   stay in the observation-generation and independent evaluation
   stage. Keep missing or occluded identities unknown.
5. Use a fixed robust loss and per-track correlation-aware confidence.
   One feature observed across many neighboring frames is still one
   identity; account for correlated observations. Predeclare any
   objective group weighting and numerical initializations, use train
   observations only to solve, and retain rejected candidates.
6. Verify fitted and original topology, actual projections, coverage
   and physical intersections. When known true 3D is available for
   evaluation, report held common-visible depth error *and* directed
   true visible points to candidate surface error, missing/excess
   visibility, separate actual empty views, and all true observable
   rear/novel-elevation coverage. Report strict source-neighbor
   intersection scopes separately; test clearance and animation separately. A true-depth oracle fit of the
   same parameter family is an evaluation-only upper-bound diagnostic.

Example stopping criterion: on the predeclared held split, adding
internal observations must reduce actual common-visible depth MAE by
at least 50% without additional strict intersections, while maintaining
required real sightlines and acceptable coverage. Require both depth and physical criteria as well as coverage. If rear surface
is missing, reject the complete component and gather additional observations
for a separately frozen follow-up.

This protocol relates to [orthographic patch fitting](orthographic-patch.md)
and [registered visual diagnostics](../qa/multiview-diagnostics.md). Evaluate RGB segmentation, feature extraction/matching, camera recovery,
hidden-surface completion, animation and artistic quality separately.
