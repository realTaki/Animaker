# Named paired rails → editable hair sheet

Optional transparent source-backed geometry construction: MIT-0 [hair-from-video](https://github.com/tonakaitaberu/hair-from-video/tree/ee88a21d40c3ab304bf0fdc4224425c26cc5086f), [geo.py](https://github.com/tonakaitaberu/hair-from-video/blob/ee88a21d40c3ab304bf0fdc4224425c26cc5086f/scripts/geo.py) sheet/ring SHA256 b6eef58631536ee2f96ca91f384d4ebc8138586b9d9c9efc8e79d4e05cb2b1eb, [build.py](https://github.com/tonakaitaberu/hair-from-video/blob/ee88a21d40c3ab304bf0fdc4224425c26cc5086f/scripts/build.py) decimate SHA256 22ee808744890fc2e8ca2bb0a78fcdcb791b3abd4e36c4291ab08c5662b7c641, [MIT No Attribution license](https://github.com/tonakaitaberu/hair-from-video/blob/ee88a21d40c3ab304bf0fdc4224425c26cc5086f/LICENSE). This is an independently adapted reusable part of that workflow, not the complete hairstyle builder, not another person's unavailable implementation. It uses the existing ruled point and brush ridge envelope. No renderer, asset, texture, weights, external model or role default included.

A single named table of spatial edge samples is useful for layered or neighboring hair pieces. Keep independently traced visible material edges, inferred shape controls and unknown depth distinct. Use direct measured point support from the calibrated video tools only where qualified; a labeled source pixel is not spatial depth by itself. For example, after making a reference guide table from the actual visible lock and a separate explicit depth inference:

```js
import {namedRailTable, commonRailStations, pairedSheetGrid,
        closedPairedSheet, selectCommonSheetRows} from './paired-sheet.mjs';

// Rows are [t, [x,y,z], sourceState], in caller model units.
// "observed" is certified physical point; "authored" is deliberate 3-D
// control; "inferred" is a declared prior/estimated depth. "unknown" has null.
const rails = namedRailTable({
  outerLeft: leftRailRows,
  sharedMiddle: middleRailRows,
  outerRight: rightRailRows,
});
const t = commonRailStations(rails, ['outerLeft','sharedMiddle','outerRight']);

const physicalSection = {
  stations: t,
  sectionDirection: outwardSectionDirection, // vector or [t,vector] rows
  frontHeight: frontHeightControls, // physical depth or [t,depth] rows
  backDepth: backDepthControls,     // independently authored
  allowInferred: true,              // explicit prior authorization; no unknown fill
  maxDepthToWidth: authorSelectedRatio,
  maxHeightSlope: authorSelectedSlope // physical height per centerline distance
};
const left = pairedSheetGrid(rails, {...physicalSection,
  left:'outerLeft', right:'sharedMiddle'});
const right = pairedSheetGrid(rails, {...physicalSection,
  left:'sharedMiddle', right:'outerRight'});

if (left.status === 'qualified' && right.status === 'qualified') {
  const closedLeft = closedPairedSheet(left);  // P, F, outward volume, rail indices
  const closedRight = closedPairedSheet(right);
  const sampleRows = selectCommonSheetRows([left,right], {
    tolerance: actualToleranceInModelUnits,
    required: authoredHandleStationIndices
  });
  // Retain this *same* row subset on both sheets if you need fewer rows.
} else {
  // Missing rails remain explicit. Add qualified evidence or clearly label an
  // independent prior before constructing any surface; do not conceal gaps.
}
```

The spatial surface is S(t,u)=(1-u)A(t)+uB(t). The front roof is S+n(t)h_f(t)p_f(u); the back is S−n(t)h_b(t)p_b(u). Roof profiles are independently editable normalized [u,value] samples, vanish exactly at both rails, and default to the existing parabolic ridge envelope. Explicit across-sample arrays can preserve a faceted shoulder/ridge or use smoother profiles. Physical heights are independently chosen/linearly interpolated authored controls, not a universal width ratio. Optional width/depth and height slope guards reject rather than clamp. Provide a section direction or raise an outward hint against a rail-derived cross direction; degenerate/inverted directions fail. At shared stations a named rail's positions are exact in both grids. This is **C0** edge continuity, not C1/G1 tangent matching, no automatic physical welding between two independently closed sheets and no guarantee of acceptable intentional overlap or material/skin blending. Mesh closure reuses each paired front/back side rail within one sheet, supports one real endpoint apex when width and both physical depth values vanish, and a finite explicit/center cap otherwise. It checks valid signed volume and nonzero faces. Validate actual exported surface, self/contact/shape/rig and view consistency separately.

For a thin, bent, finite-ended sheet, consider using one explicit physical across-rail sample roster for both surfaces (`frontU: u, backU: u`) and calling `closedPairedSheet(grid, { matchedDiagonals: true })`. This connects the same pair of physical `(t,u)` corners on both faces with opposite winding; it does not change any vertex or automatically resample existing unequal rosters. The option requires exactly equal front/back `u` values and regular finite end-capped rings; existing independent grids and true endpoint-apex fans remain available through the default path. In the actual Willow V2 33-leaf fixed-rail/694-row/11,808-triangle diagnostic, unequal-u default had 87 strict own crossings, equal-u default had 65, equal-u plus matched diagonals had 0. The latter two had precisely identical point arrays and face counts. This is local physical triangulation evidence, not a universal guarantee of clearance between neighboring locks, head contact, accurate geometry or rendered appearance. Verify the actual exported geometry and context separately.

### Measured row selection

The upstream row-reduction idea tests deviation of intermediate rows from linear interpolation between retained rows, over every column. Here all selected neighboring front/back grids share one station roster, then a common row subset. Use actual physical units, preserve authored landmarks, use a tolerance appropriate to shape. Maximum reported residual is on the **original sampled points**, not a continuous surface theorem, a Hausdorff bound, or native skin/contact validation. It can correctly retain every row.

### Optional observed signed rail correction (existing tools)

The source-inspired recipe is to use multiple eligible observed rails and adjust shared physical controls with explicit bounds. Use the existing calibrated_measurements.py residual_row plus rest_handles.py fit_handle_system, not another optimizer:

```python
from calibrated_measurements import pixel_support, residual_row
from rest_handles import fit_handle_system

# source_mask and optional owner_map are qualified actual observed maps;
# point/observed_xy refer to a stable corresponding visible rail station.
valid, reason = pixel_support(observed_xy[None], source_mask,
                              owner_map=owner_map, expected_owner=part_id)
if valid[0] and independently_actual_visible:
    row = residual_row(camera, point, observed_xy, dPoint_dControls,
                      visibility="visible", confidence=observed_confidence,
                      image_normal=oriented_actual_image_edge_normal)
    observations.append(row)
fit = fit_handle_system(observations, lower=lo, upper=hi,
                        regularizer=bounded_shape_prior)
```

A signed normal residual does not penalize an along-edge tangent shift, and existing exact perspective Jacobian includes the depth derivative. Use caller-certified same-feature/owner visibility; not all moving outline points represent the same physical material track. Recompute the rendered visibility and controls after any bounded change; verify true actual held and physical shape/clearance. No implicit application to a complete role.

### Actual previous hair geometry verification (not a new experiment)

On all three Q3/e21 B previous real-observation-derived authored flat-backed lock candidates, 16×8 section→130V/256T, this paired-rail construction reproduces **exact stored Float32 positions and triangle indices** using the original observed controls, not target native source vertices. No fit, no actual held evaluation or source geometry was read. Splitting each actual front into two separately constructed roof patches reproduces its actual existing front points exactly. Edit one named ridge by 1mm: both adjoining exact shared boundary samples move together, only this one shared station changes, the other outer rails stay exactly fixed. Missing source depth abstains. All three full and three adaptive original-author mesh GLBs reload exact physical P/I; each selected closed single lock Euler2, no self/degenerate/open/overshared/wrong-winding in this check. At source author 0.35mm original-sample tolerance, first two retain16/16 rows and third15/16 (256→240T, actual maximum sampled departure 0.230617mm). This does not evaluate interlock contact, animation, continuous surface or true source shape. Original Q3/e21 B true 3-D/contact/visual rejection remains unchanged.

[Actual native replay receipt](../../references/paired-sheet-native/receipt.json) · [Actual native candidate wire board](../../references/paired-sheet-native/actual-wire.jpg) · [Native verification script](../../tools/qa/check-paired-sheet-native.py). The script uses exact existing private e21 artifacts supplied as external input; no source geometry/observations/candidate GLB published. Run analytic implementation diagnostic: node tools/qa/check-paired-sheet.mjs (50 assertions after the exact-apex regression below, not a modeling experiment). The actual replay script takes REPO E21_PRIVATE_STUDY OUTPUT_DIR. The optional native visual board script uses the generated actual native copies in that private output directory as input. The observed source e21 failure is a reminder to use the tool as a local construction mechanism, not universal proof of acceptable hair.


### Exact shared-apex numerical regression

An authored physical endpoint with exactly equal paired rails represents one point across the entire collapsed row. Copy that point into every grid sample after direction, height, width and collapsed-end qualification; an algebraic weighted sum of identical floating-point coordinates can differ by one ULP. Keep nearby but distinct rails, non-apex rows, adaptive selection and physical validation unchanged.

[Actual Manju regression, receipts and replay scripts](../../references/paired-sheet-native/apex-regression/README.md): the previously authored 28 real independent locks used an exact-copy local workaround. The unpatched shared module falsely rejected 26, while the repaired module closes all 28. All 913 non-apex dense rows, adaptive selections, original sample residuals, and complete generated P/I/rings/rails/volume reproduce that workaround exactly; the actual existing native GLB has all 28 mapped P/I and 15×12 shared crown P/J/W exact. All six earlier e21 diagnostic GLBs are still byte-identical. The 50 analytic API assertions isolate numerical behavior; source-supported geometry and art/contact acceptance are separate. This patch does not alter the frozen role trial or physical thresholds, and it does not establish general unequal-diagonal seam continuity.
