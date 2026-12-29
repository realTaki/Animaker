# Actual Willow source qualification: a visible flared lock terminal

## Result

A usable **conditional visible depth observation** was obtained from one continuous actual Gemini head-turn reference, with no known 3D target and no model geometry in the camera or tip estimate. It is not a reconstructed entire groom, an independently calibrated physical camera, or a new accepted role. The source point is the apparent terminal tip of the same viewer-right ear curl; its hidden root and interior/other rail correspondence are unknown.

Actual user-role video SHA e35a9852a5c5b38eead09fa7ada526218c4e12640d0c537bf45fe7d053aaa66b. Same pixel crop x360:920 in 1280×720 frames 239–329; three previous historical crop pixels exactly match. Re-extraction on the same source decoded and encoded exactly 10/10. Seven selected source frames manually annotated before fitting; original frozen observations and solver SHA retained in prefit manifest.

## Measurement procedure

1. Identify visible homologous semantics in adjacent frames, not independent silhouette extrema. Manual single-reader near/far pupils, recognizable eye ink endpoints, mouth-stroke endpoints and inner ear helix; omit far markers when occluded. Treat pupils/ink as drawing correspondences with specified pixel tolerances, not exact anatomical points.
2. Fit only those **36 facial observations** in the seven views to shared latent points and a source-only approximate yaw camera, per-frame scale and visible near-pupil origin. Fix front yaw and unit scale as gauge, no donor/native coordinates in the fit; no per-frame model deformation. Result yaw 0/18.46/42.56/52.70/64.67/76.48/91.30°, scales 1–1.028, RMS1.123px/max2.839px, monotone, no scale/yaw bounds hit. Three initializations agree; 30/30 nominal data rank. The ear tragus/concha junction excluded from camera fit, triangulated first/last and checked intermediate views (max3.327px). These are source internal consistency checks, not true physical camera accuracy.
3. Use existing `base/fit/calibrated_measurements.py::triangulate_track` and `base/qa/render_views.py::Camera`, fit the visible tip from 5 frames; f299 and f319 excluded from **tip** fit but used for face camera fitting. Fixed-camera train RMS3.070px/max4.627px, acute ray angle88.70°, condition1.95. Actual two held tip errors5.275/1.093px. Geometry was neither fitted nor moved.
4. Use orthographic linear pixel tolerance intervals (±8px rectangles, optimization of each coordinate). The existing positive-ray perspective visual cone requires known perspective camera and full isolated lock mask, neither supplied here, so it is not misused. Optical flow is likewise not claimed. No true source depth, no source/geometry oracle.
5. Independently map named semantic V4c rail terminal to the actual native physical ring and project it into the exact same cameras, after the observation fit. This is useful diagnosis rather than a request to assume one-to-one topology.

## Actual source vs existing native terminal

Positive X is toward viewer-right in the front reference; +Y up; positive Z points toward the front. Camera yaw increases toward the viewer-right flank (profile looks screen-left). The metric placement is conditional on existing Willow approximate source gauge; its front sheet eye spacing71px×1.3mm =92.3mm, near pupil anchor Y1.55m and Z.087m. Film front eye spacing145.5px. This is not measured absolute physical scale/depth. The true native V4c lock is 98V/192T, exact stored F, P readback max0.000011mm from Float32 mesh data. Real terminal station1 uses IDs88–95+97, rail edge midpoint88/92 equals earlier authored midpoint within0.000007mm.

| Quantity | Source-conditioned estimate | Existing native authored/inferred terminal |
|---|---:|---:|
| X in conditional gauge | 168.85mm | 168.35mm |
| Y | 1535.60mm | 1531.15mm |
| Z | −36.70mm | +28.34mm |
| Z relative to near pupil / interocular distance | −1.340 | −0.635 |
| Held f299 source projection error | 5.28px | 85.42px |
| Held f319 source projection error | 1.09px | 103.66px |

The actual source-matched terminal appears substantially further back in this **eye-relative gauge**. This strong directional difference is more actionable than a false exact 65mm prescription. The nominal ±8px feasible Z interval is −41.25…−31.49mm in the approximate role gauge. Nominal local standard deviations (1.58,1.01,1.65mm) condition on exact cameras and manual sigma only, not source drift.

Leave-one-calibration-label-out sensitivity: 5/6 alternative point fits pass; omitting the near inner helix yields RMS5.044px/max8.251px, narrowly beyond the fixed 5/8 gate even though face fit remains good. Its feasible ±8px rectangular interval remains nonempty. Union of all tested camera variants' conditional bands is Z −42.14…−30.74mm. Deliberate ±5% scale and ±10mm eye-Z gauge-origin sensitivity expands that union to −58.60…−14.85mm; assumptions, not empirical confidence bounds. Appropriate status is a **conditional directional/interval constraint, not definitive metric depth**. Single manual reader, historically seen source, one lock terminal.

## Practical reuse

`control-table.json` gives the actual source crop coordinates, camera table, nominal/interval estimates, actual native terminal, and held errors. A role builder can apply a robust local projection penalty on the same confirmed visible semantic terminal, with independent target identity/readback, preserve source front silhouette, tune local C1 taper/curvature, then inspect actual oblique/profile rendering plus scalp, other-lock and posed contact. Do not translate the whole leaf, move an unrelated ear curl, extrapolate unknown roots, or resolve layer ordering from this one point. A new head/carrier needs to re-register the stable source eye gauge. If no usable stable landmarks or genuinely homologous endpoints, keep individual projected observations and abstain on depth. For exact metric restoration obtain independent same-object calibrated camera/scale or additional coherent source/known anchor evidence.

The actual annotated comparison shows source red, calibrated green and prior real terminal magenta, with two tip-only held frames. Original video/crops/native asset not included in handoff. `extract_frames.py` reproduces exact input pixels. Frozen source solve + exact original observation manifest retained; native readback and presentation are post-fit measurement only, no new model geometry. Runtime fit and all camera-sensitivity/triangulations 1.574 s; annotation, review and native readback separate. No automatic scientific or role acceptance.
