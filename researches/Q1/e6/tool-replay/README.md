# Optional projected quadratic source measurement tool

A narrow engineering extraction of the already measured actual Willow visible local crease-to-tip fit. It is a freely editable optional helper, not a modeling default, a camera solver, or a new research result. Only three new base files: `base/fit/projected_curve_fit.py`, documentation `base/fit/projected-curve-fit.md`, and `base/qa/test_projected_curve_fit.py`. Existing calibrated_measurements and Camera are unchanged. New-file patch apply-check passed on the inspected canonical checkout; no canonical modification by author.

- Input: explicit source camera/ordered visible polylines, train/held role and visibility, two accepted source endpoint receipts or explicit conditional controls, threshold/parameter box. Output: single source-relative quadratic if its actual held residual improves same-endpoint straight comparator. Excluded or inadequate support abstains; held and diagnostic candidate controls cannot be accidentally substituted for accepted controls.
- Actual prior Willow fit: 8 applicable camera variations + 1 helix-omission endpoint abstention reproduced exactly. Every actual control, geometrical curve length, straight and curve per-view RMS/p95/max, held gain, Jacobian condition and solver evaluation count exact. The additional optional endpoint orientation/acute-angle/condition guards all pass the eight. Same source correlated variants, not nine independent examples. Original camera/point results not refit.
- Source original video SHA e35a9852… verified and all seven actual crop bytes and decoded pixels exact. No source video, raw crops, native geometry or source mesh arrays included. Actual source annotations/point/curve receipts are those already sealed in the two existing Willow audit packages; the handoff replay verifies those exact hashes.
- 11 new mathematical/API tests (not modeled-character evidence), plus 9 existing calibrated measurement tests, pass 20/20. Actual source/held result remains scoped local visible guide only.

## Replay

Copy the three new base files into an isolated worktree or use the new-file patch. From an installed worktree:

```sh
python -m unittest base.qa.test_projected_curve_fit base.qa.test_calibrated_measurements -v

python replay_willow.py --repo "$ANIMAKE_ROOT" --tool-root "$TOOL_FILE_TREE" \
  --prior "$EXACT_WILLOW_SOURCE_CAMERA_AUDIT" \
  --study "$EXACT_WILLOW_VISIBLE_CURVE_AUDIT" \
  --source-video "$ORIGINAL_WILLOW_VIDEO" --verify-crops --out "$RECEIPT"
```

For parity using source observations only, source-video/crop verification flags may be omitted and the receipt reports that readback scope. This extraction replay does not create any model, camera fit, point fit or external acquisition. The recorded actual run included source-video and all seven crop checks.
