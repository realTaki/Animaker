# Willow actual source: from visible point observations to a local curved lock guide

## Result

Three new semantic features and one local curved terminal guide qualify under the previous source-only approximate camera gauge. The examined source is the exact original continuous Willow AI-generated head-turn video, not a known 3D object, donor/native target or synthetic study fixture. No role mesh was fitted or edited.

- Source SHA e35a9852a5c5b38eead09fa7ada526218c4e12640d0c537bf45fe7d053aaa66b. Exact seven crop pixel/encoded image hashes verified **7/7** against prior source roster (cropped 560×720). Previous audit's source face camera result b4eccd55c5083f51e35557f109dd1fea7670591d8bdee11ae6a6ff76493f3438 is frozen, not refit. Nominal source camera yaw 0/18.46/42.56/52.70/64.67/76.48/91.30°, scale 1–1.028.
- One manual reader, three independent new semantic tracks: free visible interior crease end on the flared hook (a drawn ink feature, not proven material vertex), broad temple blade terminal, and separate small pointed tuft before the near ear. The third is not identified at frontal f239 (null, not interpolated). All source views were historically seen, but actual point/curve feature observations f299/f319 withheld from these fits. Training f239,269,289,309,329.
- New points use the exact prior `triangulate_track` gates: 3+ actual visible rows, acute angle≥20°, max condition20, train RMS≤5/max≤8px, held max≤8px. Source camera still approximate. Existing prior flared-hook material terminal retained unchanged.

## Point controls

The approximate coordinate origin/scaling is the same role eye gauge; +X front viewer-right, +Y up, +Z anterior. Absolute metric accuracy is not established.

| Source region | Nominal XYZ, conditional mm | Train RMS | Actual held f299 / f319 | Camera-variant qualified |
|---|---|---:|---:|---:|
| Flared-hook interior crease free end | 141.94, 1524.43, −11.05 | 3.04px | 2.06 / 0.99px | 9/9 |
| Broad front temple blade tip | 77.21, 1531.24, +77.78 | 1.01px | 3.32 / 2.02px | 9/9 |
| Separate small spike in front of ear | 82.56, 1522.30, +37.80 | 1.51px | 0.92 / 1.87px | 9/9 |
| Previous flared-hook tip (unchanged) | 168.85, 1535.60, −36.70 | 3.07px | 5.28 / 1.09px | 8/9 prior |

The nine variants are **three camera initializations and six leave-one-face-label-out sensitivities**, not independent source measurements. New point conditional ±8px union Z ranges respectively −17.69…−6.46, +72.12…+82.79 and +32.78…+43.26mm under the shared approximate eye coordinate origin. The range ordering provides useful distinct local depth ordering; gaze/calibration/identity drift remains outside the nominal uncertainties. Assumed ±5% scale/±10mm eye-Z anchor variation broadens the bands; available in the table, not measured confidence intervals.

## Visible terminal curve (same endpoints baseline)

The interior crease begins visibly and extends toward the flared lock tip; its short end segment merges visually toward the outer edge/tip. Actual manually marked polylines in all seven views include that local observed terminal path. Only free end and prior terminal semantics establish curve endpoints. No interior same-parameter point correspondence is asserted.

Use one quadratic Bézier, no spline family search or source geometry import:
`S(t)=(1−t)^2 P0 + 2(1−t)t P1 + t²P2,;0≤t≤1`.
Endpoints use visible source point estimates. Fit only three coordinates of P1 (±20 mm relative midpoint, achieved no bounds hit) to five training traces by symmetric projected point-to-polyline-segment residual; uniform arc-length resampling is *weighting*, not correspondence. Same endpoints straight baseline.

| Control | Conditional XYZ (mm) |
|---|---|
| P0, visible crease start | (141.937, 1524.434, −11.049) |
| P1, quadratic control | (156.114, 1517.657, −27.731) |
| P2, prior terminal | (168.849, 1535.600, −36.697) |

Held symmetric path RMS straight **7.813 → 1.016px**, gain86.99%; actual held f299 / f319 RMS1.396 /0.636px, maximum held p95 3.545px. All locked curve gates pass (held each RMS≤5 and p95≤8px, mean held gain≥10%). Rank3, Jacobian condition4.18 in metre parameters. Conditional path length41.53mm (straight endpoint distance38.82mm). Across the eight applicable camera variants the curve length spans41.50–41.69mm; every variant passes except helix-anchor omission, which already invalidates the prior endpoint gate, so **no curve fit in that variant**. This is an observed local visible ink-to-tip curve guide, not a full strand centreline or a material surface/back rail reconstruction.

## Practical role use

Use the explicit named source pixel table, approximate cameras, conditional intervals and small Bézier control group to guide independently matched visible native features; new carrier re-registers source eye gauge first. Distinct tips should remain distinct curves/owners. Do not replace the entire flared lock by this short curve or infer the hidden root/width/thickness/back from it. Use independent paired visible edges or support for the sheet cross section, preserve root/neck/head clearance, evaluate true actual native geometry and posed contact. The previous native terminal readback is the only existing mesh association demonstrated; the other two source tips need independent role assignment before editing. Visible terminal curve residual is not validation of a filled hair sheet or whole hairstyle.

`control-table.json` is the direct role-local data with camera/points/intervals and per-view traces, exact source hash, prior anchor provenance and curve sensitivity range. `observations.json` + `fit_local_controls.py` were frozen before numerical fit; `result.json` preserves every actual arm and occluded/failed condition, `verify_and_board.py` independently rechecks source pixels/camera gauge and assembles the actual annotated board. Source video/crops/native assets excluded; reference previous auditable source-camera package. Fit + all sensitivity checks1.574s CPU; no new image/model generation. No whole-art or exact depth claim.
