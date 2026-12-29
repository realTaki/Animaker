# Observed local curves from registered views

Use a small editable curve where the same visible semantic feature is identifiable across several registered images. Fit independent source endpoint observations first (see [calibrated measurements](calibrated-measurements.md)), then use local visible path traces to estimate a low-dimensional curve. A blade edge, terminal shape, or visible ink crease can provide a useful projected guide without claiming complete hair geometry.

`projected_curve_fit.py` is an optional transparent Python tool. It estimates one quadratic interior control P1:

```
S(t) = (1-t)^2 P0 + 2(1-t)t P1 + t^2 P2,  0 ≤ t ≤ 1
```

P0 and P2 remain exact supplied fixed controls (metres in the caller's gauge). P1 is constrained within an explicit box around their midpoint. The method uses actual Camera projection, samples each projected guide and observed polyline uniformly by **projected arc length** and measures both directions to continuous polyline segments. This weighting improves a visible geometric path comparison; it does not create homologous interior material samples. The comparator is the straight path using the same endpoints.

## Minimal use

```python
from base.fit.calibrated_measurements import triangulate_track
from base.fit.projected_curve_fit import fit_projected_quadratic, quadratic_bezier

# Honest independently qualified same-feature endpoint observations.
# Existing row format: camera, view_id, visibility, xy, sigma_px.
point_gates = dict(min_angle_deg=20, max_condition=20,
                   max_rms_px=5, max_error_px=8, min_views=3)
start = triangulate_track(start_train_rows, **point_gates)
end = triangulate_track(end_train_rows, **point_gates)

# cameras/paths are caller-measured actual observations, not inferred source
# depth. Use one semantic identity and distinct train/held feature rosters.
views = [
    dict(view_id=v, role=split[v], visibility=visibility[v],
         camera=cameras[v], polyline_px=paths[v], sigma_px=None)
    for v in view_ids
]
guide = fit_projected_quadratic(
    views, start, end, control_offset_limit_m=.02,
    min_train_views=3, min_held_views=2,
    min_ray_angle_deg=20, endpoint_max_px=8, max_data_condition=50,
    max_held_rms_px=5, max_held_p95_px=8, min_held_relative_gain=.10)
if guide['status'] == 'accepted':
    samples = quadratic_bezier(guide['controls_world_m'],
                               [0., .25, .5, .75, 1.])
```

The supplied example tolerances describe the actual Willow lineage, not universal settings. Choose thresholds according to image resolution, source repeatability, and the geometric task **before fitting**. A declared 3D conditional control can replace a triangulation receipt using `{status:'conditional_control', xyz:[x,y,z], uncertainty_scope:'...'}`. Explicit unknown uncertainty is valid; preserve that in the report.

### Observation contract and interpretation
- Each view has a unique ID; role is `train` or `held`. Visibility is `visible`, `occluded`, `ambiguous`, `unknown` or `out_of_view`. Visible rows supply finite ordered Nx2 pixel-edge coordinates within the Camera raster. Corresponding ordered start/end semantics are caller-certified. Excluded rows may omit coordinates or camera and never enter the objective. Invalid visible coordinates raise an input error; incomplete visibility, unqualified endpoints and unmet gates return rejected.
- Only visible training rows fit P1. Held feature traces measure actual new residual and gain after fit; an observed source already used for camera calibration is **feature-held**, not an independent camera or subject holdout.
- Use the returned `controls_world_m` only when accepted. A rejected fitted result may include `diagnostic_candidate_controls_world_m` for inspection, not adoption. If the straight path already describes the source, select it rather than forcing curvature. Inadequate angles or rank/condition, reversed semantic endpoints and insufficient evidence surface separate reasons.
- The report exposes per-view errors, uncertainty scopes supplied by endpoint measurements, optional source sigma metadata, fit numerical rank/condition and acute ray angle. The measured recipe weights views and directions equally; supplied sigmas are **metadata**, not statistically independent observations or objective weights. Jacobian values and held errors are conditional observations, not confidence intervals; per-curve samples are correlated. Camera/gauge uncertainty should be varied or independently calibrated by the caller.

### From a guide to a sheet

In character work this is one local measurement operator, not a whole-groom fitter. Preserve unknown root, width and back/underside as unknown. A visible curve can guide a local semantic rail or ridge; establish the second rail/section and thickness independently, preserve native attachments, select a reasonable sampling, then render real held/reference views and check native topology/pose/clearance. Re-register the gauge when a carrier changes. Existing curve and paired-sheet math can be freely composed or edited rather than constrained to this interface.

## Actual source engineering verification

Existing Willow user reference video SHA256 `e35a9852a5c5b38eead09fa7ada526218c4e12640d0c537bf45fe7d053aaa66b`; exact prior source-only cameras and manual visible path from previous practical follow-up. Seven actual 560×720 crop files and decoded pixels verified 7/7. Five training feature views f239/269/289/309/329; two held feature views f299/319. Source is a coherent segment of an AI-generated turntable, *not* known true camera calibration or a native geometry oracle.

The actual observed local crease-to-tip path, not hidden root or full lock centreline, original result against straight same endpoints: mean held symmetric RMS **7.813→1.016px**, held view RMS1.396/0.636px. Exact source-only conditional guide length41.53mm; no true metric ground truth. Three camera initializations and six leave-one-face-label-out sensitivities replayed from stored inputs: **8/9 accepted; 1 abstain** when helix omission made the earlier terminal endpoint unqualified. These are correlated variants of the same source, not nine independent examples.

Standalone extraction reproduces all eight historical usable controls, path lengths, straight/quadratic per-view RMS/p95/max, held gains, Jacobian conditions, and solver evaluation counts **exactly** (all deltas0). The new explicit ray-angle/endpoint/control-condition guards passed those eight; omission abstains before fitting. This is evidence of a working measurement function on actual manually annotated input, not proof of complete hairstyle reconstruction or artistic acceptance. Eleven new pure mathematical/API regressions include held mutation nonleakage, ambiguous/occluded rows, rejected endpoints, unordered semantics, rank/condition, raster validation and orthographic/perspective projection; the existing nine calibrated-measurement tests also pass. No role mesh, source video, raw crops or new model assets in the utility package.

Run tests with `python -m unittest base.qa.test_projected_curve_fit base.qa.test_calibrated_measurements -v`. The separate actual-source replay script consumes the exact prior source camera and curve audit receipts; optional original source video/crop hash readback verifies actual inputs without new fitting of cameras or endpoints.
