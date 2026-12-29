# Visual-ray feasibility intervals from calibrated masks

[visual_ray_intervals.py](visual_ray_intervals.py) is a small optional CPU observation utility, not a depth estimator or mesh generator. It converts an already calibrated perspective pixel ray into a bounded metric depth grid and retains samples compatible with a qualified roster of whole-target silhouettes. The finite observed/prior box, step and signed silhouette tolerance are explicit assumptions. Use it alongside [calibrated point measurements](calibrated-measurements.md) and existing depth observations; it is complementary to optical-flow ray-cloud estimation and local visible-depth lift.

Use an actual physical pixel identity and calibrated view. The silhouette cone must be the target's complete projected footprint where qualified, not a small visible fragment after another object occludes it; an incomplete fragment can rule out legitimately hidden shape. Exclude unsupported views or declare the uncertain geometry separately. The query camera must be perspective so the positive ray starts at its real camera location. Existing Camera pixels have centres at (i+.5,j+.5); projection is existing projection_jacobian, shifted by .5 for bilinear samples of raster-centred signed distance.

    from base.fit.visual_ray_intervals import visual_ray_intervals
    result = visual_ray_intervals(
        query_camera, observed_xy, lower_world, upper_world,
        ((cam, whole_target_bool_mask) for cam, whole_target_bool_mask in qualified_views),
        step_m=.001, tolerance_px=1., max_narrow_width_m=.012)
    for row in result["rows"]:
        print(row["feasible_intervals"], row["single_width_m"], row["status"])

Depth entries are along the query-camera forward axis in metres, not distances down the normalized ray or depth from the target plane. Each contiguous run is [minimum sampled depth, maximum sampled depth, sample count]; width counts one grid cell. Multiple disjoint intervals, one sample, broad interval, no support or outside-box are explicit states. Even a single narrow interval establishes **feasibility only**; no midpoint or invented unique depth is returned. Sample count includes only positive depths in the bound; the discrete grid is not a continuous proof. Use independent observed depth/normal/tip identity and held physical/art checks before constructing a guide.

The method reuses the signed silhouette feasibility logic measured in the actual private Q3/e25 study, which drew on pinned [hair-from-video](https://github.com/tonakaitaberu/hair-from-video/tree/ee88a21d40c3ab304bf0fdc4224425c26cc5086f) field.py concepts. The general adapter uses the existing Camera convention, not a second camera fitter. The exact original e25 ray sample and mask computation was separately validated with a historical record adapter (MIT-0 camera record source pin). The unit fixture checks numerical behavior/abstention, not a synthetic character or a new research result.

## Actual source-backed replay

[Actual scalar receipt](../qa/visual-ray-interval-evidence/actual-e25-replay.json): 60 exact original private Miku selected-profile queries, all 192 frozen masks, 11,580 samples and 971 feasible. Every interval list, sample count and narrow qualification exactly matches the original actual e25 result; interval width difference 0 mm. 22 narrow intervals in total are **not** 22 recovered direct measurements: only 1/2 extra missing-rail intervals were inferred in the original combined direct/interval pipeline. Rail coverage remains 17/30 and 19/30 vs required 24/30, so the original method abstained before geometry or held scoring. See the [original measured Q3/e25 experiment](../../researches/Q3/e25/experiment.ipynb). This repeat validates the observation operator's implementation and explicit uncertainty, not full rail recovery. Source/franchise-qualified original and derived captures, camera/annotation/geometry arrays remain private, with only code, hashes and these aggregate outcomes retained.

The unit tests are in [test_visual_ray_intervals.py](../qa/test_visual_ray_intervals.py) and run in the normal Core test discovery. Authorized repeat using the original private source observation workdirs (no model acquisition or new fit):

    python -m base.qa.visual_ray_interval_native_check \
      --e24 /path/to/original-e24-work --e25 /path/to/original-e25-work \
      --receipt /tmp/visual-ray-replay.json

The replay checks exact external input hashes, uses existing saved masks and queries only, and writes aggregate scalar evidence. Its original source identity, receipt, and exact native sample protocol should remain unchanged; timing depends on hardware. No role/default import or new dependency is required.
