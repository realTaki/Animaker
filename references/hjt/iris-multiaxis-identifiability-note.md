# Multi-axis silhouette observability: isolated iris domain challenge

**Result: reject the reconstructed complete layer.** One private controlled technical exercise on a mature stylized reference (see `references/hjt/` for scope and provenance), after the earlier planar and shallow-curved thin-layer successes and the iris frontal-cap failure. This is aggregate research evidence, not a source asset, release, learned model, or exam-role acceptance.

## Fixed experiment

Two actual isolated optical bases have 60 source triangles each. Use the same seven calibrated binary masks for both model families: front, yaw ±45°, pitch ±35°, and rear yaw ±135°. The isolation/segmentation and exact camera are observation oracles; ordinary generated RGB/video does not supply them automatically. In this test no internal marker coordinates, true source P/I, triangle IDs, or source depths enter fitting.

Both models use a single star-domain radial outline from the actual front mask, an independently generated 24-station × four-ring chart plus center (97 vertices, 168 triangles per independent layer), one frozen shared camera registration, and five unknowns: depth origin, two tilt coefficients, signed sagittal amplitude, and maximum polar extent. For direction \(\phi\), station \(j\), use \(\theta_j=j\Theta/4\), radial factor \(\sin\theta_j/\max_k\sin\theta_k\), and sagittal displacement proportional to \(\cos\theta_j-1\). Family A permits nominal extent ≤90°; B permits extent strictly beyond 90°. Both use identical topology, two amplitude-sign restarts, identical coordinate-search proposal counts (121 per restart), symmetric actual triangle-raster mask distances and an IoU penalty, with equal camera weighting. All four actual generated GLBs were frozen together before evaluation. Fit CPU time for all four was about 35 seconds.

Independently verified nine preceding camera receipts (62 distinct prior camera pairs). Ten fresh held camera pairs were prospectively sealed, disjoint from all those prior cameras and training. The independent rendering worker generated only train RGB/masks first, then generated the sealed ten held views exactly once after receiving the joint immutable candidate freeze. Held data include true source depth for evaluation only. This is genuinely fresh camera holdout on **one already known source**, not an independent character or statistically independent population sample. Both optical bases remained nonempty in every fresh held image. No fit, parameter selection, or family choice was performed using these held outcomes.

## Fresh-held aggregate results

| Metric, two bases × ten held views | A: nominal front domain | B: permitted beyond tangent |
| --- | ---: | ---: |
| Actual model triangles per base |168|168|
| Mask IoU, macro |0.6442|0.6979|
| True mask coverage, macro |84.17%|94.59%|
| Common-visible depth MAE, macro |4.186 mm|3.454 mm|
| Directed true-visible nearest-surface mean |2.860 mm|2.636 mm|
| Rear true-mask covered pixels |340 / 456|407 / 456|
| Rear true-pixel weighted recall |74.56%|89.25%|
| Rear predicted pixels |984|1,018|
| Rear common-visible depth MAE |0.980 mm|0.507 mm|
| Strict original-other-layer triangle intersections, per base |0 / 10|0 / 0|
| Self and candidate–candidate strict crossings |0|0|

The source original other-layer strict intersections are 0/0. Both candidate charts have one degree-two intentional open boundary, no orphan vertices, degenerate triangles, or nonmanifold edges. B has zero strict intersections with the four earlier independently reconstructed optical layers as well. These are static strict triangle tests, not clearance, tangency or animation certification. Common-visible depth deliberately excludes missing mask pixels and is paired with coverage; all aggregate nearest-surface distances are directed from actual visible source sample points, not whole closed-volume distance.

The preregistered acceptance rule was ≥20 percentage-point improvement in **rear true-pixel weighted** recall, ≤10% relative regression in overall directed nearest error, and zero strict original-other-layer/self/mutual crossing. B improved weighted rear recall only +14.69 pp, nearest error ratio 0.922 and all strict gates pass. **Reject B under the original rule.** Do not substitute the larger macro recall change after seeing the results. B also predicts 2.23× as many rear pixels as genuinely exist; improving recall by overdraw is not physical shape recovery.

## What is identified, and what is not

Independent evaluation-only actual source visibility census: a pure frontal source view shows 50/60 and 47/60 true source triangles across the two bases. The seven training views reveal 60/60 on each; the ten fresh held views also reveal 60/60, with none exclusively first seen in held. Seeing a triangle somewhere in the source image is **not** an observation of its three-dimensional coordinates. Binary silhouette cones constrain occupied image rays, not unique intersection depth, orientation, material association, or curve shape. The experiment demonstrates insufficient reconstruction under this observation/family/optimization combination; it is not a proof that all possible multi-view methods are mathematically unidentifiable for this particular complete source.

There is a further precise discretization limitation: B allows a continuous polar curve beyond the 90° tangent, but four equal-angle radial stations need \(\Theta>180/1.75\approx102.86°\) for the final sampled radius to be smaller than its predecessor. Both optimized B extents remained between 95° and 97°; the actual generated meshes had **zero front-nonfacing triangles**, unlike the true reference's real rear-facing domain. Thus this matched-budget experiment does not establish that a *realized* fold-over domain was recovered, nor isolate domain geometry from sampling and optimizer effects. Physical front-nonfacing count, source rear support, and emitted mesh—not a nominal parameter labeled “wrapped”—must be verified before making that claim. Do not tune this chart against the same held poses.

For a separate prospectively designed original synthetic experiment, enforce a real tangent station and an outer station beyond it at equal topology budget; quantify observation Jacobian/singular values, correspondence supervision vs silhouettes, and competing physically valid solutions with matched masks and different surface depths. Keep truly fresh held renders and the exact independently known generator parameters for evaluation. Separate camera error from shape ambiguity and visible coverage from shape depth. A new experiment needs a new predeclared protocol, not post hoc promotion of this candidate.

No proprietary geometry, imagery, original shader, recovered role-specific arrays, or source parameter assets are included in this note.
