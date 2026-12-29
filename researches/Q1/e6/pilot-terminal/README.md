# Pilot actual source: face camera qualifies; long temple tip rigidity fails

## Result and action

**Do not use either fitted full 3D point as a role control.** One actual continuous Pilot hair-turn source gives a useful conditional face camera but both genuine near-side temple terminal tracks fail the fixed-point consistency gate, primarily in the vertical image coordinate. The existing motion research WIP remains byte-exact. No new role candidate, no geometry edit, no new Q/e.

Actual source film SHA `4e2f21f6acc88930aeddd15087c9e84e1d57cdafe811f0010b77eac2f12e9fa6`, canonical `tasks/pilot/inputs/turntables/gemini-head-hair-bare-body.mp4`. Seven same-side frames 0,15,30,45,60,75,89 decoded exact 7/7, plus separate actual bare front f240 source gauge exact. One manual reader used original raw pixel grids and named homologous features, with null for occluded/ambiguous far eye or ear marks. Source historically viewed during role practice, but exact feature observations/solver frozen before numerical fitting. No native role vertex/landmark coordinates used in camera or target solve.

## Camera: qualified internally but not true calibrated 3D

Face-only shared latent shape + per-view yaw/scale and near-pupil translation. 33 actual facial rows, six calibration labels plus near-pupil frame anchor. Approximate orthographic yaw magnitudes fitted from source, not frame number. Three initializations agree, 7/9 camera+independent ear sensitivity variants qualify. Omitting the mouth endpoint creates a scale-bound issue; omitting the outer upper ink also fails the camera gate. The named-unit Jacobian condition ~4066 reflects latent front-pixel/radian parameters; full rank alone is not exact camera certainty.

| f | yaw | scale |
|---:|---:|---:|
|0|0.00°|1.0000|
|15|−0.28°|1.0013|
|30|−14.54°|0.9935|
|45|−34.45°|0.9799|
|60|−57.59°|0.9819|
|75|−77.26°|0.9678|
|89|−95.77°|0.9354|

Camera RMS1.506 / maximum3.450 px (gates 4/8); monotone, 30/30 data rank, no nominal bounds hit. Independent visible ear concha branch junction trained only f45/f89, checked f60/f75: **1.941/1.374px** (gate each ≤6). Internal consistency, not recovered physical camera truth.

## Two actual source temple ends: primary 3D reject

Two visible, distinct drawn free ends (broad dark near long forelock, neighboring fine prong immediately behind it), not sliding extrema across all hair. Both visible in seven views, hidden root/section and whole strands unknown. Source-only face camera includes all seven frames; the *target-only* held f45/f75 were excluded from the five target fitting frames f0/15/30/60/89. Same existing `triangulate_track` gate: ≥3 visible observations, acute view angle≥20°, condition≤20, train RMS≤5/max≤8px, held max≤8px. Actual geometry of rays is well-conditioned (84.50° / 1.845), but neither target is a fixed 3D correspondence at these pixel tolerances.

| Target | Train full RMS/max (px) | Actual held full errors (px) | ±8 px full feasible band |
|---|---:|---:|---|
| Broad temple tip | 10.886 / 17.886 | 12.418 / 8.569 | Empty |
| Fine neighboring tip | 15.010 / 26.478 | 12.616 / 17.198 | Empty |

The primary utility intentionally withholds XYZ on reject. The annotated board reproduces **diagnostic rejected training-only numerical projections** (original train residual parity <1e−7 px) to show actual held errors; no rejected XYZ is returned as a modeling control. Zero camera sensitivity variants qualify either full target. In the conditional face-registered front-pixel gauge, the source main-tip vertical offset spans601.5…630.18px (28.68px), fine569.5…609.87px (40.37px). Train horizontal/vertical residual RMS respectively2.635/10.562 and0.934/14.980 px. This is consistent with nonrigid source hair motion, source-video scale/shape drift, or residual camera/semantic uncertainty; not proof of any one cause or a true physical 3D difference.

## Separate post-gate explanatory horizontal-only observation

Fit only the horizontal equation on the same frozen train cameras and target observations; no vertical residual or 3D point accepted. Two-column rank2, condition1.550.

| Target | X-only train RMS | X-only held f45 / f75 | Conditional X/Z (mm) |
|---|---:|---:|---:|
| Broad temple tip | 2.635px | 3.614 / 2.197px | −68.62, +104.64 |
| Fine neighboring tip | 0.934px | 0.182 / 1.210px | −88.31, +94.30 |

Absolute scale/depth are *not* observed physical truth. Existing source-only head design uses H=.23m from bare front f240 crown181/chin687, actual bare source interocular156.5 px; hair-source front eye spacing158 px. This gives conditional 0.45023mm/front pixel, approximate eye anchor X−35.57 / Y1524.77 / Z87mm (unobserved Z origin, not native geometry used for calibration). Across seven qualified camera variants, source-only ±8px horizontal X/Z bands: main X−72.57…−66.41, Z100.59…107.57mm; fine X−91.76…−85.32, Z90.46…99.20mm. Assumed ±5% scale and ±10mm eye-Z origin sensitivity broadens main Z89.91…118.60, fine80.29…109.81mm. These assumptions are not confidence intervals. A same-camera shared-gauge diagnostic provides conditional main-minus-fine relative Z 1.82…16.65mm before common scale sensitivity (additive eye origin cancels). Useful for **future prospectively locked drift-robust horizontal/relative-depth control**; do not turn this post-gate finding into a complete position or edit instruction.

## Practical reuse and reproduction

- The source has coherent facial motion but may not preserve absolute temple hair length or vertical geometry over its generated turn; the actual full-body role film also has a different hair-length observation. A source-drift-aware method needs evidence on coordinate-wise consistency, actual visible feature identity/curve association and consistent gauge. A single front/profile fit with all coordinates forced is not appropriate here.
- Original source camera and actual observed pixels in `source-roster.json` / `observations.json`; calibrated result in `source-result.json`; separate explanatory horizontal diagnostic and rejected held projections in `source-terminal-diagnostic.json`; machine-readable no-3D-control table in `control-table.json`. The actual source board shows observed and diagnostic projections.
- Original source scripts `extract_frames.py`, `solve_observations.py`, `diagnose_and_board.py`. To reproduce, copy source-only package to new external writable directory, create `source/` and `results/` and `annotation/`; run extractor with exact authorized canonical repo root and roster, verify source and observation manifest hashes, then solver and diagnostic script. Uses installed NumPy/SciPy/PIL/OpenCV and existing `base/fit/calibrated_measurements.py`, `base/qa/render_views.py`. Original actual frames not bundled; extract exact original source by SHA. Runtime source camera+all sensitivity checks1.178s; actual source inspection/annotation/board/review separate. Existing native role remained unchanged; no third-party source/raw native model included.
