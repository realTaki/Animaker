# Q1/e4 — Cyclic-Orbit MAP Auditing and Exact Slice-Raycast LOVO Calibration on Real AI and Actual Game-Model 8-View Sheets

**Status:** Completed (actual game-model renders + actual AI-generated 8-view sheets; CPU-only, zero GPU/training).

## Question & Hypothesis

Can an unsupervised, pure-CPU viewing-geometry auditor—using masks and appearance with a prescribed full-orbit prior—detect wrong-side AI flips and large yaw mismatches in 2×4 turnaround sheets, calibrate view angles via leave-one-view-out (LOVO) visual-hull consistency with an explicit abstention gate, and improve downstream 3D reconstruction on sealed actual game geometry?

## Method (`camera_audit.py`)

Given an 8-view orthographic turnaround sheet (nominal yaws `0°, 45°, 90°, 135°, 180°, 225°, 270°, 315°`), the auditor runs in **3.4–4.9 s pure CPU** through four stages:

1. **Adaptive Foreground Extraction & Canonical Vertical Normalization (`S=96`)**: Removes corner/bottom text captions, uses border flood-fill with a low-contrast line-art closing fallback, and normalizes vertical foreground span to `0.78 S`. An explicit **mask-quality gate** (`ABSTAIN_MASK_UNRELIABLE` if minimum panel foreground `< 0.45 × median`, `< 600 px`, or nominal LOVO IoU `< 0.55`) marks unreliable masks; consumers use the audit status before using any estimates.
2. **Exact 64-State Zero-Centered Cyclic-Orbit MAP Solver**: Over the 6 non-cardinal views (`2^6 = 64` hemisphere flip states `θ_i ↔ -θ_i mod 360°`, anchored by `n_flips ≤ 3` and parsimony penalty `-0.18` per flip), maximizes the sum of:
   - **Zero-centered signed chiral contrast** over all 28 pairs `(i < j)`: `w_ch(y_i, y_j) = exp(-(d_same/45)^2) - exp(-(d_mirr/45)^2)` multiplied by `C_app(i, j) = 0.40 (same_iou - mirr_iou) + 0.60 (same_zncc - flip_zncc)`, where ZNCC blends eroded interior intensity (`0.4`) and Sobel gradient magnitude (`0.6`).
   - **Per-view mean-normalized opposite-pair epipolar silhouette match**: averages `mirr_iou(i, j)` over each view's assigned 180° opposite(s) (preventing clique edge-multiplication when two panels collide on one angle).
3. **Exact Alias-Free Slice-Raycast LOVO Visual Hull**: Exploiting the exact decoupling of horizontal rows at `elev = 0°`, carves a full 1:1 `96³` voxel visual hull per held-out view and projects via pull-sampled raycasting along depth (eliminating the checkerboard grid-aliasing holes of sparse forward point splatting).
4. **Uncarved-Axis-Safe Conflict Gate & Abstention-Gated Continuous Refinement**: When an opposite view is dropped, the missing projection axis inevitably leaves visual-hull phantom corners; uncarved-axis views are therefore checked by physical hull **containment** (`|M_i ∩ P(H, θ)| / |M_i|`) rather than raw IoU. Continuous yaw refinement (`±22°`) runs only on carved-axis inliers and is accepted **only** if mean LOVO IoU improves by `≥ 0.008` with worst-view regression `≥ -0.015`.

## Results

### 1. Actual Game-Model Controlled Perturbation Suite (18 Scenarios, 144 Views)

Evaluated across three real HJT game-model configurations kept strictly private outside Git: **Lumine (`10000007`)** `head_hair` (5,633 T; SHA256 `4ff5fbe1...`), **Ningguang (`10000027`)** `upper_head`, and **Ningguang (`10000027`)** `full_long_hair` (waist-length split back curtains testing crop/anatomy invariance).

| Model | Scenario | True Conflicts | Pred Conflicts | All-8 Yaw MAE (deg) | Inlier Yaw MAE (deg) | Ref Gate | CPU (s) |
|---|---|---:|---:|---:|---:|---|---:|
| Lumine `head_hair` | Clean exact | `[]` | `[]` | `0.00 → 0.00` | `0.00 → 0.00` | Abstain | 4.11 |
| Lumine `head_hair` | Yaw drift (`±14°`) | `[]` | `[]` | `9.75 → 6.25` | `9.75 → 6.25` | Accept | 4.11 |
| Lumine `head_hair` | Flip `p7 (315→38)` + drift | `[7]` | `[7]` | `14.12 → 4.25` | `4.29 → 4.29` | Abstain | 3.94 |
| Lumine `head_hair` | Flip `p6 (270→85)` + `p7` | `[6, 7]` | `[6, 7]` | `32.50 → 0.62` | `0.00 → 0.00` | Abstain | 3.47 |
| Lumine `head_hair` | Flip `p1 (45→318)` + drift | `[1]` | `[1]` | `14.25 → 3.88` | `3.86 → 3.86` | Abstain | 3.79 |
| Lumine `head_hair` | Swap `p1 ↔ p7` | `[1, 7]` | `[1, 7]` | `22.50 → 0.25` | `0.00 → 0.00` | Abstain | 3.44 |
| Ningguang `upper_head` | Clean exact | `[]` | `[]` | `0.00 → 0.00` | `0.00 → 0.00` | Abstain | 4.18 |
| Ningguang `upper_head` | Yaw drift (`±14°`) | `[]` | `[]` | `9.75 → 7.25` | `9.75 → 7.25` | Accept | 4.29 |
| Ningguang `upper_head` | Flip `p7` + drift | `[7]` | `[7]` | `14.12 → 3.75` | `4.29 → 3.71` | Accept | 3.81 |
| Ningguang `upper_head` | Flip `p6 + p7` | `[6, 7]` | `[6, 7]` | `32.50 → 0.38` | `0.00 → 0.00` | Abstain | 3.48 |
| Ningguang `upper_head` | Flip `p1` + drift | `[1]` | `[1]` | `14.25 → 3.62` | `3.86 → 3.86` | Abstain | 3.76 |
| Ningguang `upper_head` | Swap `p1 ↔ p7` | `[1, 7]` | `[1, 7]` | `22.50 → 0.25` | `0.00 → 0.00` | Abstain | 3.40 |
| Ningguang `full_long_hair` | Clean exact | `[]` | `[]` | `0.00 → 0.00` | `0.00 → 0.00` | Abstain | 4.19 |
| Ningguang `full_long_hair` | Yaw drift (`±14°`) | `[]` | `[]` | `9.75 → 7.25` | `9.75 → 7.25` | Accept | 4.09 |
| Ningguang `full_long_hair` | Flip `p7` + drift | `[7]` | `[7]` | `14.12 → 3.25` | `4.29 → 2.86` | Accept | 3.72 |
| Ningguang `full_long_hair` | Flip `p6 + p7` | `[6, 7]` | `[6, 7]` | `32.50 → 1.12` | `0.00 → 0.00` | Abstain | 3.40 |
| Ningguang `full_long_hair` | Flip `p1` + drift | `[1]` | `[1, 5]` | `14.25 → 12.50` | `3.33 → 2.00` | Accept | 3.63 |
| Ningguang `full_long_hair` | Swap `p1 ↔ p7` | `[1, 7]` | `[1, 7]` | `22.50 → 0.25` | `0.00 → 0.00` | Abstain | 3.35 |

**Aggregate (18 scenarios, 144 views):** TP = 18, FN = 0, FP = 1, TN = 125 (100.0% recall, 99.2% specificity, 94.7% precision). Mean all-view yaw MAE across the 18 scenarios was 15.52° → 3.05°; continuous refinement was accepted in 6/18. The three configurations come from two actual source models with the same six perturbation patterns. Clean exact views triggered zero false refinements (3/3 abstain); yaw-drift views triggered positive refinement (3/3 accept, reducing MAE from `9.75°` to `6.25°–7.25°`).

### 2. Real AI 8-View Sheets & Sealed Downstream 3D Reconstruction (Lumine `10000007`)

On `references/hjt/generated/head-with-hair-eight-view-ai.png`:
- Flagged the visually annotated wrong-side panel **`p7 (nominal 315°)`** (MAP margin `+1.47`, CPU `4.64 s`). The estimate `38.0°` is near a reported `40.0°` matched rendering of the known model. The reported all-8 comparison, `14.25° → 3.88°`, measures agreement with those reference matches; the AI panel’s true camera remains unknown.
- **Downstream 3D Visual Hull Reconstruction** evaluated against **10 sealed held Lumine cameras** (`±22.5°, ±67.5°, ±112.5°, ±157.5°, ±30°`) and the **sealed 5,633 T true 3D surface** (head-height normalized `H`):

| Reconstruction Input | Held-10 Mean IoU | Held-10 Min IoU | 3D Sym RMS / H | 3D Sym P95 / H |
|---|---:|---:|---:|---:|
| Raw AI 8-view (nominal, un-audited) | `0.8487` | `0.8396` | `0.04524` | `0.09091` |
| Raw AI 8-view (shifted, un-audited) | `0.8483` | `0.8380` | `0.04766` | `0.09445` |
| **Q1/e4 Audited AI (drop conflict `p7`)** | **`0.8868`** | **`0.8703`** | **`0.04022`** | **`0.08495`** |
| **Q1/e4 Audited AI (re-tag `p7 → 38°`)** | **`0.8880`** | **`0.8717`** | **`0.04035`** | **`0.08497`** |
| Oracle Exact 8-view (upper bound) | `0.8954` | `0.8814` | `0.04202` | `0.08901` |

Removing or re-tagging `p7` recovers **81.6%–84.2%** of the Held-10 silhouette IoU gap between Raw AI and Oracle Exact 8-view (`+0.0381` to `+0.0393` IoU) and cuts 3D symmetric surface RMS/H by **10.8%–11.1%**. (Note: the exact visual hull is an outer superset of concave face/neck regions; slightly narrower AI hulls sit marginally closer in RMS/H to interior concavities than Oracle Exact while trailing on true outer silhouette Held-10 IoU `0.8880 < 0.8954`.)

On `references/hjt/generated/face-shell-eight-view-ai.png`: no reported conflicts (`[]`). Notably, continuous silhouette refinement (`Ref=True`, LOVO `0.8246 → 0.8400`) slightly shifts diagonal yaws because the AI hallucinated a solid rear skull on an open single-sided face shell—illustrating Q1's hypothesis that cross-view shape hallucination can trade shape error for continuous yaw drift even when discrete flip detection is exact.

### 3. Recorded audit on separate generated concept sheets

The recorded runner applies the same parameters to generated sheets. Conflict annotations are visual assessments, not calibrated camera truth:

| Public AI Sheet | Audit Status | Pred Conflicts | Visual annotation | LOVO IoU | CPU (s) | Finding |
|---|---|---:|---:|---:|---:|---|
| `manju` `head-with-hair` | `VALID` | `[5, 7]` | `[5, 7]` | `0.9421` | `3.54` | **TP=2, FP=0, FN=0** (`225°→134°`, `315°→44°` visually annotated flips flagged) |
| `manju` `head-bald` | `VALID` | `[]` | `[]` | `0.9361` | `4.71` | **0 FP** |
| `willow` `head-bald` | `VALID` | `[5]` | `[5]` | `0.9612` | `3.95` | **TP=1, FP=0, FN=0** (subtle real flip on `225°` ear/cheek caught blind) |
| `willow` `head-bald v2` | `VALID` | `[5]` | `[3, 5]` | `0.9580` | `4.24` | **TP=1, FP=0, FN=1** (`p5` L/R flip caught; `p3=135°` drawn as front-left `45°`, same-hemisphere F/B error outside `θ↔-θ` state space) |
| `willow` `head-with-hair` | `ABSTAIN_MASK_UNRELIABLE` | — | `[]` | `0.3291` | `3.50` | Correctly abstained on pale cream hair with open-neck line-art flood leak (`px_min=460`) |
| `pilot` `head-with-hair` | `VALID` (mismatch) | `[1, 2, 3]` | Quarter-arc `0°–90°` | `0.8076` | `3.60` | Sheet is a one-sided `0°–90°` arc, not a `360°` turnaround; the algorithm still returns VALID; the known sheet type makes this input ineligible for the full-orbit estimator |

![Q1/e4 Summary](q1_e4_summary.png)

## Known Scope Boundaries & Next Steps

1. **Same-hemisphere front/back errors** (e.g., `willow` `head-bald v2` panel `p3`: nominal `135°` rendered as front-left `45°`, both facing left) fall outside the 64-state left-right flip space `θ ↔ -θ` and motivate a future 4-state dihedral (`θ, -θ, 180-θ, θ-180`) orbit extension.
2. **Low-contrast open line-art segmentation** (`willow` `head-with-hair`) is properly caught by `ABSTAIN_MASK_UNRELIABLE` as a status flag; the diagnostic conflicts [6, 7] still appear in the receipt, and would benefit from a learned/contour-closing foreground mattor when pale hair meets pale canvas.
3. **Downstream geometry**: Cleaning camera conflicts recovers the visual hull up to `0.888` Held-10 IoU, showing a source-specific benefit of conflict selection and re-tagging. The historical Q3/e4 demo used nominal yaws due to a handoff bug; its corrected runner separates selection from estimated-camera fitting.

The per-panel normalization fixes foreground height and centers each panel independently, so actual scale and original horizontal registration are not recovered. The 64-state orbit prior assumes a complete level turnaround, and LOVO measures consistency with the remaining views of the same sheet. Shape drift and camera error can be confounded, as in [Q1/e2](../e2/README.md). The published aggregate provides per-view metrics; independent regeneration of the known-model perturbations and downstream meshes requires their original evaluation driver and private input receipts. The published AI-sheet runner can be replayed directly. On an independent ARM replay the eight sheet statuses, conflict IDs and refinement decisions matched the archive; seven of eight sets of reported camera fields matched exactly, and the maximum LOVO score difference was 0.0007.

## Reproduction

Public AI sheets (approximately 33 s CPU): write a new receipt, with metadata-based eligibility alongside the original audit status.
```bash
python3 researches/Q1/e4/run_ai_sheet_audit.py --output /tmp/q1-e4-replay.json
python3 -m unittest discover -s researches/Q1/e4 -p 'test_*.py'
```
Artifacts: `camera_audit.py`, `run_ai_sheet_audit.py`, `public-sheets-receipt.json`, `actual-summary.json`, `q1_e4_summary.png`, `q1_e4_summary.svg`.
