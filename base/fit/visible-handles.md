# Visible semantic handles and physical rest fitting

Use a single registration for the baseline and every candidate. Fit visible semantic peaks from registered 2D images using source-specific masks and a visibility callback. Distinct calibrated views provide depth support; omit occlusions.

- `registered_box` derives a fixed isotropic image transform; `read_box` reuses it. Reuse the transform for all candidates.
- `tip_from_mask` uses the largest semantic connected component. `edge_peaks` considers each continuous support segment independently; omit missing columns. `assign_visible` matches unique 2D peak locations one-to-one and preserves unmatched handles; forbidden candidates cannot be selected at any finite accepted cost.
- `fit_handle` estimates one fixed rest-space XYZ displacement from calibrated 2×3 projection Jacobians/observed pixel deltas and confidence weights. The per-axis physical bound is explicit. The condition guard applies before regularization; two nearly identical camera directions cannot identify depth. Omit occlusions, validate a held-out view and inspect the real subdivided/posed mesh for face/cloth crossings.

Neutral tests are in `base/qa/test_rest_handles.py` and `base/qa/test_visible_handles.py`, part of `npm test`. Source: Pilot real-role measurement implementation through 77cfbf43 (private role observations remain in that branch), independently replayed 22 calibration + seven check observations with unchanged matched coordinates and physical corrections after domain guards. The asset-independent module uses Pillow for offline fitting/tests.
