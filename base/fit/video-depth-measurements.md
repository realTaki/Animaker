# Video flow → calibrated visible depth observations

Optional editable CPU functions adapted from **hair-from-video** at [ee88a21d40c3ab304bf0fdc4224425c26cc5086f](https://github.com/tonakaitaberu/hair-from-video/tree/ee88a21d40c3ab304bf0fdc4224425c26cc5086f). Source [depth.py](https://github.com/tonakaitaberu/hair-from-video/blob/ee88a21d40c3ab304bf0fdc4224425c26cc5086f/scripts/depth.py) (flow, sm, one; SHA256 dc7b6979ee911f04eecdd49540fb3976d7c7b0f43e27b4068facccafb5a37033) and [field.py](https://github.com/tonakaitaberu/hair-from-video/blob/ee88a21d40c3ab304bf0fdc4224425c26cc5086f/scripts/field.py) (Field.lift; SHA256 dadf60eb2fcf02c8407a7baee434fb1ba40035a1848e58c90c8815fb19bf0f67) are MIT No Attribution ([license](https://github.com/tonakaitaberu/hair-from-video/blob/ee88a21d40c3ab304bf0fdc4224425c26cc5086f/LICENSE), SHA256 6c8478a9db9b483a3e95188a2118720570fa1c65da5bc83). No upstream asset, renderer, bundled dependency, custom global config, model weights, OS/GPU requirement or provider call is included.

Use `video_depth_measurements.py` when a designer supplies a registered video and useful visible feature/image support. It composes with [calibrated_measurements.py](calibrated_measurements.py); no new camera convention or camera fitter. NumPy/SciPy are existing Python geometry dependencies. OpenCV is optional for actual DIS flow/sampling; it is not needed to use the batch ray solver or raw depth support from an existing observation cloud. Source frames and masks are caller-supplied. Treat the code as a readable starting point: edit thresholds and paths for the actual role and validate the effects.

### 1. Actual adjacent optical flow and continuous track qualification

```python
from video_depth_measurements import adjacent_dis_pair, chain_visible_tracks

# rgb, masks, train_ids are existing registered input frames and separately
# qualified same-visible-component masks, never fitted candidate render IDs.
flows = {}
for a, b in approved_adjacent_pairs:
    flows[a, b], flows[b, a] = adjacent_dis_pair(rgb[a], rgb[b], color_order="RGB")

# canonical coords use i+.5, j+.5; masks use actual discrete raster support.
# explicit_next and explicit_previous are contiguous approved frame IDs,
# excluding the start (up to nine hops each with default sampling).
tracked = chain_visible_tracks(
    start_id, observed_xy, [explicit_next, explicit_previous], flows, masks,
    approved_frames=train_ids, sample_hops=(3, 6, 9), reciprocal_px=.6)
```

Original algorithm: DIS preset 2/finest scale 0, bilinear sampling per hop, then forward/backward consistency `||f(p)+b(p+f(p))|| < .6px`. Adjacent consistency checks optical displacement, not true physical identity. With the caller's observed same-instance masks, every intermediate point must remain inside the visible raster support. A failed track stays unavailable. Explicit paths/approved IDs protect held-frame separation; there is no automatic wrapping or reading of an inferred frame. Count start and sampled observations, not all intermediate hops. Default sample spacing and reciprocal threshold are author choices, not universal constants. Return the actual per-hop counts and sampled visibility/status; unsupported 2D entries are NaN.

### 2. Compute a batch of calibrated ray-intersection estimates

```python
from video_depth_measurements import triangulate_ray_tracks

cloud = triangulate_ray_tracks(
    tracked, cameras, min_views=4, min_angle_deg=8,
    max_ray_condition=2500, max_mean_error_px=.7,
    max_error_px=None, pixel_sigma_px=1)
good = cloud["accepted"]
world_xyz = cloud["xyz"][good]                 # metres in the caller's frame
acquisition_frame_ids = [start_id] * len(world_xyz)
```

For unit ray directions `d_i` and origins `o_i`, solve the data-only 3×3 normal matrix `A = Σ(I−d_i d_iᵀ)`, `b = Σ(I−d_i d_iᵀ)o_i`, `AX=b`. The implementation checks the actual visible sampled ray count, rank and matrix condition, largest acute ray separation (collinear opposed rays give no 3D depth), positive perspective depth, exact calibrated pixel reprojection mean and optional worst ray error. It returns explicit rejection causes and NaN XYZ where not accepted, plus per-view errors, actual conditions and nominal local position uncertainty from the exact pixel Jacobian. Condition here is of A, not a stacked projection Jacobian. The nominal sigma assumes correct correspondences, fixed camera and stated pixel sigma; it is not an empirical error bound for drifting/generated views. This dense throughput adapter uses line LS, not nonlinear robust refinement; an independently identified sparse feature can instead use the existing calibrated bridge's robust `triangulate_track`.

### 3. Raw visible-depth support along independently traced rail observations

```python
from video_depth_measurements import VisibleDepthSupport

support = VisibleDepthSupport(all_observed_xyz, all_acquisition_frame_ids,
                              cameras[guide_id],
                              allowed_source_frames=explicit_local_train_ids)
r = support.query(visible_rail_xy, radius_px=3, min_points=5,
                  front_quantile=.12, depth_band_m=.012,
                  min_front_points=1, min_source_frames=1,
                  visible=caller_certified_rail_visibility)
# r["xyz"][r["accepted"]] are local observed estimates only.
# r["raw_count"], r["foreground_count"], r["foreground_source_frames"],
# r["foreground_depth_spread_m"] help choose trusted versus unknown controls.
```

Projection is calibrated on the target guide camera. Select nearby observed cloud points in screen radius; sort camera-axis depths, choose the integer order statistic at 12%, and take the median of the foreground group below that anchor +12mm (source author defaults). This rule may mix neighboring/occluded physical surfaces and the group's total spread can exceed 12mm because it includes depths nearer than the anchor. Expose local and foreground depth ranges, minimum number/diversity, optional depth interval and spread guard. For perspective, camera-axis depth is not Euclidean ray length; the function correctly uses the ray/back-axis dot to place an accepted point. For orthographic, signed forward depth is measured from the target plane. The raw lift deliberately leaves missing stations missing; any later interpolation or curve smoothing is a visible separate shape prior. A visual-cone feasible interval (other optional tools) constrains but does not itself identify a material surface. Use existing curve/brush/surface tools only where geometry and depth support actually warrant it, then verify independent actual held views and physical contacts.

### Qualified actual evidence (not a modeling success)

From the exact frozen [Q3/e24](../../researches/Q3/e24/experiment.ipynb) private authorized native hair case, two actual RGB adjacent pairs (packed views48,96) reproduce stored Float16 forward/backward DIS fields exactly, all four comparisons. Bounded actual observed start frames replay 9,527 and9,022 pixels; accepted 4,054 and4,920 respectively, exact membership, exact stored Float32 XYZ and mean reprojection value agreement. No native source target mesh read, no full 192-frame recomputation, no new shape. All60 raw query counts for the prior traced pair of actual rails match original frozen diagnostics; first16/30, second17/30 accepted, exact raw foreground depth values, accepted backprojection residual <6e−14px. The other27 remain NaN. Foreground accepted depth spread reaches ~19mm. Q3/e24 originally stopped before fitting; e25 visual-cone complement still only17/30 and19/30 qualified and direct depth conflicts across views. Good optical flow/reprojection therefore does not establish enough visible rails, true point identity, actual hair geometry, art quality or hidden surface. These are engineering parity checks, not a new successful experiment.

See [receipt](../qa/video-depth-evidence/native-replay.json) and [native verification script](../qa/video_depth_native_check.py). Verification accepts explicit paths to the existing private e24 study and pinned MIT-0 source checkout, which are not bundled, plus output path. Standard local analytic API regression: `python base/qa/test_video_depth_measurements.py`. Analytic fixtures test implementation conventions/guards only; they are not research results or substitute for source-backed modeling evidence.
