# Registered multiview diagnostics (v1)

One board and a numerical receipt from actual registered captures. This is the image-analysis part of the [whole-form artistic gate](../../skills/design-to-3d/references/checkpoints.md#whole-form-artistic-gate), **not** a fitting algorithm, a renderer, an artistic score or a physical collision test. It uses the already pinned QA dependencies (NumPy, SciPy distance transforms/connected components and Pillow). These implement the same four image-analysis operations commonly done with OpenCV; no new OpenCV package is required.

## Inputs and split

First freeze the actual editable cage/mesh and render with the same camera, pose, common scale, dimensions and crop as the registered reference. Keep two or three entire angular ranges and a light direction out of shaping and selection, where genuine observations allow this. Use `heldout` only for truly reserved views or lights; adjacent frames or already inspected ranges from the same turn are regression evidence (`regression`), not new blind data. If there is no trustworthy reference, use `unobserved` and inspect only actual geometry; never fill the gap with mirrored or invented source masks. Use `inferred` for generated design interpretations, separate from `observed` input. An inferred head under hair is not the observed face or back of a real reference. No source maps or role data belong in shared code.

For each view prepare, all in the **same registered pixel grid**:

- Source and model RGB (or RGBA only if every alpha value is 255), and independently produced hard masks `L`/1-bit 0 or 255. No resizing, thresholding, image warp, per-feature translation or alpha compositing is performed by the CLI. An explicit valid-region mask means white=observable, black=occluded, cropped, uncertain or source unavailable. The actual model mask comes from a real depth-tested silhouette/semantic ID pass, not from brightness of the beauty render. Source masks are manually/algorithmically checked observations of the same semantic part. For visible region comparisons when hair conceals skin, do not mark hidden skull, ears or neck as source background.
- Optional linear **actual rendered** camera-space Z-distance `.npy`, float32 or float64, positive on every actual mask foreground pixel, NaN on all background pixels, in metres, millimetres or clearly declared normalized `head-height` units. Use the **same non-antialiased pixel support** for actual mask and depth. Depth must be evaluated from actual posed/render geometry, not inferred from source RGB, light/color, a synthetic normal map or normalized device depth. All views share fixed display range; report clipped values. This only displays the actual model's depth, never computes unmeasured reference depth or 3D gaps from pixels.
- From the **first actual authored cage**, optional true binary projected edge mask of the low source polygons, including orbital loops, mouth, ear and jaw control edges. Render under the same camera and overall registration. Use depth-tested `visible` edges with a low-cage surface depth prepass, or explicitly label `x-ray` edges. Do not claim subdivided or GLB tessellation edges are original authored quad flow. Hash the actual authored cage artifact (which may be a numeric source asset, mesh, or scene), retain the original edge provenance, and overlay the captured wire directly onto the same registered source. No inferred or decorative lines count as actual mesh wire.

The manifest and optional hashed camera/depth/wire receipt files describe upstream capture provenance. This CLI checks inputs, sizes, declared asset/cage hash and image hashes; it **does not prove** an image was rendered by that asset or camera. Check actual [geometry receipt](geometry-receipt.md), matrices/pose/lights and edge IDs before capture. Crop/register the reference once, not separately per candidate. For an unobserved direction omit `source_rgb`, `source_mask` and `valid_mask` entirely; no comparison is reported.

## Command

Run from the repository root using a fresh private output directory (its parent must exist):

```sh
python -m pip install -r base/qa/requirements.txt
python -B base/qa/multiview_diagnostics.py /private/registered/manifest.json /private/registered/round-01
python -B -m unittest discover -s base/qa -p 'test_multiview_diagnostics.py'
```

Paths below are relative to the manifest or absolute. Replace placeholder hashes with the real SHA-256 of the artifacts. The source/mask/image files are not repository fixtures.

```json
{
  "protocol": "multiview-diagnostics-v1",
  "asset": {"path": "actual.glb", "sha256": "<64 lowercase hex digits>"},
  "registration_id": "locked-round-01",
  "registration_note": "Same scale, registered crop, neutral pose, camera matrices and geometry receipt; lower cuff is unobserved.",
  "error_limit_px": 12,
  "min_region_pixels": 4,
  "holdout_guard_deg": 10,
  "depth": {"representation": "linear-camera-z-positive", "units": "m", "display_limits": [2.8, 3.2]},
  "wire_asset": {"path": "authored-cage.json", "sha256": "<64 lowercase hex digits>", "topology": "authored-polygon-edges"},
  "views": [
    {
      "id": "front", "yaw_deg": 0, "split": "fit",
      "source_kind": "observed", "observation_note": "Source frame 12, original observed feature region only",
      "camera_id": "frozen-cam-front", "camera_receipt": "camera-receipt.json",
      "light_id": "key-left", "light_split": "fit",
      "source_rgb": "front-source.png", "source_mask": "front-source-mask.png", "valid_mask": "front-valid.png",
      "render_rgb": "front-actual.png", "render_mask": "front-actual-mask.png",
      "depth_npy": "front-actual-linear-z.npy", "depth_capture_id": "actual-z-front", "depth_receipt": "depth-receipt.json",
      "wire_mask": "front-low-cage-visible.png", "wire_mode": "visible", "wire_capture_id": "actual-low-front", "wire_receipt": "wire-receipt.json"
    }
  ]
}
```

Repeat view records for front/oblique/profile/back, selecting useful actual angles and declared held-out groups. Use normalized yaw [-180,180], unique IDs, and `split` and `light_split` from `fit`, `heldout`, `regression`, `diagnostic`. A positive `holdout_guard_deg` set before fitting rejects fitted/held-out yaw groups too close to one another in the *supplied manifest*; neither this check nor a declared ID proves real independence. It also rejects a light ID used as both fit and heldout. If no depth passes, omit the top-level `depth` and per-view depth fields; if no real wire passes, omit `wire_asset` and per-view wire fields. Optional camera/depth/wire receipt paths are hashed in report. `wire_asset.topology` can be `authored-polygon-edges` or `authored-triangle-edges`, according to the actual authoring mesh, independent of export tessellation.

## Read the single board

1. Source over actual RGB; exact black/white masks side by side (unknown is gray). Compare identity and major shape at normal size before interpreting numbers. Read both whole-frame silhouette and interior features. Red=source-only, cyan=model-only, white=coincident contours in overlay. The projected wire overlay is the actual low-cage edge mask on source (magenta), not detected source strokes; x-ray is clearly labelled when used. When source is unavailable, wire is shown on model only.
2. A fixed-range **signed projected error** heatmap highlights source-only versus model-only. Intensity represents nearest observed opposite foreground in pixels, within a connected observable region. No target support means the distance is unmeasured (strong sign remains). Report both boundary directions, missing/extra area, coverage, worst/95th percentile (unmeasured counts included), and component directional horizontal/vertical contiguous runs. Euclidean distances are raster distances, not geodesics or physical surface displacement, and do not bridge disconnected observable regions. The true model depth is a separate near-red/far-blue fixed-scale display; absent data says not captured. This is not RGB difference relabelled as depth.
3. Yellow flags visible **enclosed projected openings** only when the source visibly expects foreground and the actual complete model mask lacks it. Missing silhouette is not automatically an internal gap, and neither projected gap nor mask agreement proves a physical crack/clearance or lack of contact. Check actual part IDs and depth/sections (e.g. two surfaces along the real ray), then the mesh/part [strict crossing gate](triangle-crossings.md), near-clearance, and motion separately. Never infer a 3D relation from source RGB alone.
4. Auto-select up to two significant connected discrepancy crops, one missing and one extra whenever both occur, even on the same high-IoU view. Preserve the frame, crop and sign. Review the whole board plus these crops, prioritize one or two responsible large-form changes, and use at most one or two actual inspection rounds per sculpt step. If tuning keeps failing, return to the earliest erroneous cage/shape instead of optimizing the score. Keep measured frames and truly held-out views distinct. Do not tune on opened held-out results and continue calling them blind.

The CLI saves `diagnostic-board.jpg` and `report.json`; it will not overwrite earlier evidence. Exact source/input/shipping hashes and numerical coverage are in the report. Its limit is 24 views, a 4,194,304-pixel per-view mask and 12,582,912 total pixels to avoid accidental excessive output. The synthetic test includes an 80-pixel notch and an 80-pixel excess at **97.53% IoU**, both 8-pixel horizontal runs; the missing notch's nearest-Euclidean residual is only 5px because the nearest surface can be above/below. Both regions must be visible in crops. Identical masks with different lighting give zero geometry-mask residual. These diagnostics support, but never decide, the user-facing whole-form artistic gate.
