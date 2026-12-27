# Testing surface observability, not just silhouette fit

A single front-visible 2.5D chart with a fixed parameter model can fit outer
silhouette support and still infer incorrect interior depth or omit
unobserved rear-facing surface. The following is a controlled research
method, not an accepted universal reconstruction operator.

## Shape/observability experiment

1. **Freeze the observation and evaluation split.** Record common camera
   matrices/scale/image origin and true allowed component identities.
   Do not infer per-image scale or yaw from a filename. Separate real
   visible observations from isolated-component oracle observations;
   record truly missing/occluded regions. Use separate known-geometry
   exercises from design/exam images. Do not choose parameters using held
   or hidden ground truth.
2. Construct an independent finite front-domain mesh, chosen component
   primitive and explicit small parameter family. A graph in front
   image coordinates is not a complete closed volume. Record topology,
   shape assumptions, parameter bounds and initial guesses. Use the
   same vertex/index topology across competing families whenever possible.
3. With registered horizontal orthographic yaw, intersect the actual
   candidate planar-XY triangles with image scanlines. At each segment
   endpoint evaluate depth by the actual candidate triangle's barycentric
   interpolation. Project the endpoints. Keep only triangle portions
   facing the given camera (in an x-monotone graph this is positive
   projected x derivative). Compare the union's visible horizontal
   extent with observed nonempty silhouette intervals. Do not force a
   hidden boundary to a zero surface or add unknown backfaces. Penalize
   an observed row with no visible candidate, preserve actual row support
   counts, and test the actual exported triangle mesh separately.
4. **Discriminating ablation:** compare the same parameter family on the
   same fit views with and without independently identified *interior*
   2D feature correspondences. Use calibrated 2D reprojection of source
   barycentric positions for the candidate; marker IDs must refer to the
   same physical surface. Do not equate neighboring optical-layer marks
   with features on the underlying surface. When using a known 3D
   renderer to create synthetic markers, only the quantized visible
   pixel centers and IDs may enter the estimator; true depth/geometry
   stay in the observation-generation and independent evaluation
   stage. Missing or occluded identities are not created or revived.
5. Use a fixed robust loss and per-track correlation-aware confidence.
   One feature observed across many neighboring frames is still one
   identity, not independent new spatial evidence. Predeclare any
   objective group weighting and numerical initializations, use train
   observations only to solve, and retain rejected candidates.
6. Verify fitted and original topology, actual projections, coverage
   and physical intersections. When known true 3D is available for
   evaluation, report held common-visible depth error *and* directed
   true visible points to candidate surface error, missing/excess
   visibility, separate actual empty views, and all true observable
   rear/novel-elevation coverage. Report strict source-neighbor
   intersection scopes separately; zero strict crossings are not a
   minimum-clearance or animation proof. A true-depth oracle fit of the
   same parameter family is a separate upper-bound diagnosis, never a
   claim of real 2D inference.

Example stopping criterion: on the predeclared held split, adding
internal observations must reduce actual common-visible depth MAE by
at least 50% without additional strict intersections, while maintaining
required real sightlines and acceptable coverage. Passing only the depth
or physical condition does not certify shape. A controlled result with
better depth but missing actual rear surface is still a rejected full
component and evidence for improving the observable domain, not for
increasing parameter count or picking another radius on the held set.

This protocol relates to [orthographic patch fitting](orthographic-patch.md)
and [registered visual diagnostics](../qa/multiview-diagnostics.md). It does not replace the whole-character
artistic gate or imply actual RGB segmentation, feature extraction,
matching, camera recovery, unknown-surface completion or animation.
