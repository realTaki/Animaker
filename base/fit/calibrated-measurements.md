# Calibrated point and signed rail measurements

Use actual registered views to constrain a stable semantic/material point or curve station before selecting a geometric family. This bridge composes the existing [Camera and raster](../qa/render_views.py), [rest-handle solver](rest_handles.py), [paired rail geometry](paired_eye_rails.py) and freely editable curve/surface tools. It supplies the missing measurement operators, not another automatic correspondence model, camera fitter, mesh construction or default role import.

## Projection and inverse rays

For the existing `Camera`, let `q=(P-target)@axes.T`, with axes right, up, toward the camera. Image axes are right/down; `(h,w)=Camera.size`, pixel centers are `(i+.5,j+.5)`. Base scale `s=h/span`.

```
orthographic:
    xy = (w/2,h/2) + s*(qx,-qy)
    dxy/dP = s*[right; -up]

perspective (distance D):
    k = D/(D-qz)
    xy = (w/2,h/2) + s*k*(qx,-qy)
    dxy/dP = s*k*([right; -up] + outer((qx,-qy),back)/(D-qz))
```

The renderer's nearness is orthographic `qz` or perspective `k`, not a common metric depth. Use `Camera.towards` if a camera-specific physical depth is needed.

```python
from base.qa.render_views import Camera
from base.fit.calibrated_measurements import projection_jacobian, pixel_ray

cam = Camera(target=[0,.9,0], span=.3, yaw=-45, pitch=10,
             size=(512,640), distance=.85)
xy, jac, near = projection_jacobian(cam, world_points)
origin, direction = pixel_ray(cam, xy)
```

Both operators accept a single point or a batch. Orthographic rays are infinite lines through the target plane (no physical camera origin); perspective rays start at the calibrated camera position, with the positive direction toward the model. Arguably small nonzero camera angle differences can still leave depth badly conditioned. The explicit checks below matter.

## Fixed-identity point observations

Record the same material point (not independent silhouette extrema) and explicit source-visible status in each registered camera. The Agent/designer establishes point identity; `pixel_support` checks already-observed valid/owner raster support at the declared pixel. It does not classify an input image, make up labels, verify arbitrary subpixel occlusion, or assert that a projected contour belongs to the same physical vertex. A different owner, missing region or unobservable station should be classified as excluded, not given pixel `(0,0)`. In a real image-only task, the visibility decision comes from observed evidence; do not silently substitute a reference mesh's hidden truth.

```python
from base.fit.calibrated_measurements import pixel_support, triangulate_track

observed_ok, status = pixel_support(annotated_xy, observed_valid_mask,
                                    owner_map=observed_component_ids,
                                    expected_owner=component_id)

# camera_a/b/c are already registered; xy_a/b refer to one fixed station.
obs = [
  dict(view_id='a', camera=camera_a, xy=xy_a,
       visibility='visible', sigma_px=.7),
  dict(view_id='b', camera=camera_b, xy=xy_b,
       visibility='visible', sigma_px=.7),
  dict(view_id='c', visibility='occluded')   # no fake coordinates
]
result = triangulate_track(obs, min_angle_deg=12, max_condition=30,
                           max_rms_px=1.25, max_error_px=2.5)
```

Thresholds are illustrative (and used for the specific native check below), not universal. The point solve uses a data-only weighted intersection of camera rays as initialization, then robustly minimizes exact registered reprojection residuals. It reports number of usable views, maximum *acute* angle between ray lines (opposite collinear views are not independent), unregularized rank/condition, per-view pixel residual and ray parameter. A rejected track has a reason and **no inferred xyz**. Accepted nominal world-coordinate covariance/std comes from the explicit fixed-camera weighted Jacobian's inverse information. That is local sensitivity to the chosen independent pixel noise; it is not a confidence interval accounting for swapped semantic points, inconsistent AI views or uncertain calibration.

## Signed curve/rail row for the existing shared solver

A meaningful visible edge can constrain a curve station in an image without forcing the tangential coordinate onto a different physical surface. The caller supplies corresponding traced station/segment and an oriented local 2D normal `n`, and the physical derivative `D = dP/dcontrols` of their own mesh/curve/brush. With `u=π(P)`, target observation `q`, the signed target offset is `n·(q-u)` and the Jacobian row is `n·Dπ(P)·D`. Without an image normal both pixel-axis residual rows are returned. This is compatible with our established linearization convention (`J*edit≈delta`).

```python
from base.fit.calibrated_measurements import residual_row
from base.fit.rest_handles import fit_handle_system

row = residual_row(cam, rail_point, traced_xy, control_derivative,
                   visibility='visible', image_normal=oriented_trace_normal,
                   confidence=.85)
# Iterate the visible rows from actual matched station/view identities.
rows = [r for r in rows if r is not None]
edit = fit_handle_system(rows, lower=control_lower, upper=control_upper,
                         max_condition=30)
```

An excluded row returns `None`; keep it out of the solver. The existing fitter checks the unregularized shared data matrix before applying any ridge/smoothness prior. A rank-one local edge alone cannot determine full depth or a whole curve. Reproject and requalify visibility after an edit; the correct correspondence need not survive a large movement. Use station labels, monotone rail order and true observer support, and inspect actual render/mesh behavior before accepting shape or attachment. Choose the shape function independently.

## Actual native engineering check

Private authorized [CC0 GirlA kemomimi — Kutsushita](https://hub.vroid.com/en/characters/5271108759876567944/models/6364672505953706157), native source exact SHA256 `3e8227dc015855987713dda4cac03ef842a403b700d86ac8c3cedd13738a24f2`. Actual 392T cat-ear outer shell in full 14,423T native context (hair and fur occlusion retained), 56 native triangle centroids and 58 native material boundary edge midpoints, fixed deterministic roster. The independent source/evaluator checks exact continuous ray-front identity and raster support before rounding to observed pixel centers. Native geometry provides fixed material identity and camera/visibility oracle; it is not a model or coordinate input to the triangulator. Six fixed level cameras per modality; two separate elevated views never supplied as solver observations.

| Actual accepted observations | Orthographic | Perspective |
|---|---:|---:|
| Material centroids accepted | 33 / 56 | 34 / 56 |
| True 3D point RMS | 0.253 mm | 0.223 mm |
| Elevated-view projection RMS (observably visible accepted points) | 0.355 px | 0.328 px |
| Native physical boundary midpoints accepted | **2 / 58** | **2 / 58** |
| True 3D boundary point RMS (only the two accepted) | 0.443 mm | 0.415 mm |

The visible boundary is materially ambiguous across yaw: **56 of 58 boundary midpoint tracks abstain** for insufficient visible support in each modality. A useful signed edge constraint is not necessarily a triangulable fixed material point. For one actually qualified three-view station per modality the existing shared solver using returned point/signed rows reduced the recomputed local residual 0.080→0.051px and 0.224→0.206px respectively; native true point error decreased slightly, not a whole geometry change.

Projection/near values match existing Camera exactly (observed max delta 0); ray incidence residual 1.52e−16m; actual signed normal Jacobian matches independent finite difference (max 8.70e−7 px/m). Nine math/API regression tests cover projection/inverse, mixed modes, true line degeneracy, conditioning, occlusion, source owner support, wrong association observations, and direct existing solver compatibility. This is a measurement-tool verification with exact camera and source-identity-assisted observations, not autonomous video correspondence or shape reconstruction.

[Actual source native board](../qa/calibrated-measurement-evidence/actual-native-calibrated-measurement.jpg) · [aggregate receipt](../qa/calibrated-measurement-evidence/native-calibrated-measurement-receipt.json). No raw donor data, candidate mesh or role defaults distributed.

```sh
python -m unittest base.qa.test_calibrated_measurements -v
python base/qa/calibrated_measurement_native_check.py --source "$GIRLA_VRM" --repo . --out "$OUT"
```
