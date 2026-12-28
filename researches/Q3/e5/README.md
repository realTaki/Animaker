# Q3/e5 — Multi-primitive compositional editable hair (crown-core separation + competing volumetric masses and tapered locks)

**Current study: [experiment notebook](experiment.ipynb).** Open the notebook directly to inspect the executed 3D model-vs-generated hair renders, error diagnostics, and live `efb09d6` AI-sheet replay.

**Status:** completed — across three known-geometry reference hair subsets (Lumine `hair_cap`, Lumine `full_hair`, and Ningguang `upper_hair`) under a matched `≤ 1,680 T` ceiling and shared Layer-1 shell grid, adding mask-only crown-top separation and a 3D-triangulated sculpted volumetric mass/bun primitive (`Arm 4`) resolves [Q3/e4](../e4/README.md)'s Ningguang Layer-2 regression and achieves the best `Val2 IoU`, `Held11 IoU`, `Held8 IoU`, and `3D Sym RMS/H` across all three hairstyles. Elevated frontal-view (`+25°`) hole filling remains an open single-layer limitation, and corrected same-sheet generated-AI holdout tests confirm that un-segmented full-head silhouettes still require hair-vs-face isolation before isolated hair gains translate end-to-end.

## 1. Scientific question & hypothesis

In [Q3/e4](../e4/README.md), Layer 1 (`open-front arched shell + smooth lower nape inner lining`) reduced 3D symmetric surface error and pooled hole false-fill on both Lumine `hair_cap` and Ningguang `upper_hair`, but Layer 2 (`tapered hanging ribbon locks`) improved Lumine while degrading Ningguang (`Held11 IoU 0.8280 → 0.8065`, `3D RMS/H 0.02590 → 0.03182`). Two structural causes were identified:

1. **Grid confounding & crown stretching:** `Q3/e4` used different Layer-1 mesh grids between `Arm 2` (`16×36`) and `Arm 3` (`15×34`), and pinned the shell apex to the global silhouette top `z_top`, stretching the cranial dome upward whenever an off-axis high bun protruded above the head crown.
2. **Single-primitive Layer-2 mismatch:** Representing all multi-view residuals with downward-hanging cylindrical ribbons forces compact off-axis volumetric features (high buns, chignons, side loops) to be approximated by drooping strands.

**Hypothesis:** Under a strictly nested Layer-1 grid (`15×34` shell + `152 T` nape = `1,138 T`) and common `≤ 1,680 T` pure-CPU mask-only ceiling:
1. Detecting off-axis upper crown protrusions strictly from the 6-view filled visual hull (`occ_z < 0.50` above the cranial dome by `≥ 0.05 H`) separates the cranial dome apex (`z_crown_top`) from elevated buns without per-character rules.
2. Letting **3D multi-view residual-triangulated volumetric hair masses** (`80 T`, 9 controls, restricted outside the front face-window opening) compete directly against **tapered hanging hair locks** (`44 T`, 7 controls, 2D + 3D-triangulated seeds) on the same Fit6 hole-aware objective will:
   - recover Ningguang's off-axis high bun and reverse `Q3/e4`'s Layer-2 regression on `upper_hair`,
   - recover Lumine's long detached cheek/shoulder side locks on `full_hair` (`hair_cap + side_lock_1 + side_lock_2`), and
   - maintain or improve accuracy on Lumine `hair_cap` without breaking validation-based arm selection.

## 2. Frozen protocol & four nested arms (`≤ 1,680 T`, pure CPU, mask-only)

All four arms fit strictly from **6 level orthographic masks** (`0°, ±45°, ±90°, 180°` at `128×128`), use zero 3D ground truth during fitting, apply zero per-character hyperparameter retuning, and enforce `T ≤ 1,680`:

- **Arm 1 (`arm1_radial_closed`, 1,260 T, 14 controls):** Single-valued closed radial shell (`18×36`, Q3/e2 class baseline).
- **Arm 2 (`arm2_arched_shell`, 1,138 T, 18 controls):** Shared Layer-1 open-front arched cranial shell (`15×34 = 986 T`) + smooth lower nape inner lining (`152 T`).
- **Arm 3 (`arm3_ribbon_only`, ≤ 1,680 T, `18 + 7L` controls):** Exact same Layer-1 grid (`1,138 T`) + greedy tapered hanging ribbon locks (`44 T` each, monotonic Fit6 acceptance `Δloss ≥ 0.0007`).
- **Arm 4 (`arm4_multi_primitive`, ≤ 1,680 T, `18 + 9M + 7L` controls):** Mask-only crown-top separated Layer-1 (`1,138 T`) + competitive Layer-2 combining tapered hanging locks (`44 T`, `Δloss ≥ 0.0007`) and 3D-triangulated sculpted volumetric masses (`80 T`, `Δloss ≥ 0.0015`, triangle-parsimony factor `(80/44)^0.45`, max 4 masses, constrained outside the open front face window).

Frozen solver (`compositional_hair.py`, SHA256 `ee22a09eb81529191a4c90b787c163dfd29c62a8cdc8c890cec041a193870579`) was developed solely on `Fit6 + Val2`, then evaluated once at full `640×640` across `Val2` (`[(45,-25), (-90,25)]`), `Held11` (`[(±22.5,0), (±67.5,0), (±112.5,0), (±157.5,0), (0,25), (0,-25), (180,25)]`), `Held8` (`[(15,20), (-15,-20), (75,-15), (-75,15), (135,20), (-135,-20), (165,-10), (-165,10)]`), 3D symmetric surface distance (`15,000` area-weighted points/mesh, `seed=42`, normalized by `H_part`), and structural proxies (inward-facing area % and multi-hit radial ray %). Both **pooled** (pixel-weighted) and **macro** (view-mean) hole false-fill rates are reported, including the elevated frontal `(0°, +25°)` view.

## 3. Known-geometry evaluation across three actual reference hair subsets (`640×640`)

### 3A. Lumine (`10000007`) `hair_cap` (`1,702 T`, `H = 0.27488 m`, bob + bangs)

| Arm | Tris (M/L) | Controls | Val2 IoU ↑ | Val2 HF (pool) ↓ | **Held11 IoU ↑** | **Held11 HF pool / macro ↓** | **(0°,+25°) HF ↓** | **Held11 Depth/H ↓** | **Held8 IoU ↑** | **Held8 HF pool / macro ↓** | **3D Sym RMS/H ↓** | **3D P95/H ↓** | CPU (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Q3/e2` Fixed-hem (published) | 1,680 | 16 | 0.7129 | 91.79% | 0.8161 | 99.99% / — | — | 0.0749 | — | — | 0.05788 | — | — |
| Arm 1 (Radial closed) | 1,260 (0/0) | 14 | 0.8685 | 100.00% | 0.8862 | 100.00% / 100.00% | 100.00% | 0.0489 | 0.8990 | 100.00% / 100.00% | 0.04222 | 0.09279 | 17.7 |
| Arm 2 (Arched shell) | 1,138 (0/0) | 18 | 0.8149 | 1.66% | 0.8654 | **2.00%** / **25.55%** | 100.00% | 0.0461 | 0.8755 | **10.64%** / **64.25%** | 0.03583 | 0.07579 | 18.5 |
| Arm 3 (Ribbon only) | 1,270 (0/3) | 39 | 0.8411 | 6.66% | 0.8822 | 3.89% / 27.35% | 100.00% | 0.0428 | 0.8878 | 11.66% / 66.09% | 0.03242 | 0.06857 | 27.8 |
| **Arm 4 (Multi-primitive)** | **1,634 (4/4)** | **82** | **0.8739** | 14.56% | **0.9017** | 10.35% / 32.51% | 100.00% | **0.0414** | **0.9061** | 16.54% / 73.51% | **0.02900** | **0.06030** | **58.3** |

### 3B. Lumine (`10000007`) `full_hair` (`2,073 T`, `H = 0.36391 m`, `hair_cap + side_lock_1 + side_lock_2`)

| Arm | Tris (M/L) | Controls | Val2 IoU ↑ | Val2 HF (pool) ↓ | **Held11 IoU ↑** | **Held11 HF pool / macro ↓** | **(0°,+25°) HF ↓** | **Held11 Depth/H ↓** | **Held8 IoU ↑** | **Held8 HF pool / macro ↓** | **3D Sym RMS/H ↓** | **3D P95/H ↓** | CPU (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm 1 (Radial closed) | 1,260 (0/0) | 14 | 0.8210 | 100.00% | 0.8101 | 97.31% / 97.32% | 99.59% | 0.0440 | 0.8202 | 98.79% / 82.89% | 0.04135 | 0.10023 | 18.2 |
| Arm 2 (Arched shell) | 1,138 (0/0) | 18 | 0.7694 | 11.01% | 0.7844 | 24.07% / 45.71% | **72.73%** | 0.0407 | 0.8001 | 14.86% / 65.66% | 0.03647 | 0.08045 | 17.5 |
| Arm 3 (Ribbon only) | 1,490 (0/8) | 74 | 0.8174 | 4.69% | 0.8477 | 22.75% / 43.70% | 72.87% | 0.0345 | 0.8566 | 14.17% / **60.88%** | 0.02740 | **0.05970** | 36.4 |
| **Arm 4 (Multi-primitive)** | **1,606 (2/7)** | **85** | **0.8302** | **4.63%** | **0.8553** | **20.87%** / **42.24%** | **72.73%** | **0.0338** | **0.8621** | **13.12%** / 61.65% | **0.02738** | 0.05981 | **59.7** |

### 3C. Ningguang (`10000027`) `upper_hair` (`2,396 T`, `H = 0.44800 m`, `hair_main[z≥1.36] + hair_bun`, zero retuning)

| Arm | Tris (M/L) | Controls | Val2 IoU ↑ | Val2 HF (pool) ↓ | **Held11 IoU ↑** | **Held11 HF pool / macro ↓** | **(0°,+25°) HF ↓** | **Held11 Depth/H ↓** | **Held8 IoU ↑** | **Held8 HF pool / macro ↓** | **3D Sym RMS/H ↓** | **3D P95/H ↓** | CPU (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm 1 (Radial closed) | 1,260 (0/0) | 14 | 0.7950 | 63.36% | 0.8170 | 57.20% / 62.11% | **50.70%** | 0.0464 | 0.8205 | 60.83% / 68.37% | 0.03082 | 0.07022 | 16.2 |
| Arm 2 (Arched shell) | 1,138 (0/0) | 18 | 0.7867 | 12.66% | 0.8073 | 15.98% / 38.12% | 96.25% | **0.0438** | 0.8132 | 18.32% / 30.88% | 0.02831 | 0.06077 | 21.0 |
| Arm 3 (Ribbon only) | 1,402 (0/6) | 60 | 0.7891 | 24.42% | 0.8108 | 24.45% / 52.22% | 96.48% | 0.0557 | 0.8160 | 24.62% / 30.71% | 0.02847 | 0.06397 | 34.3 |
| **Arm 4 (Multi-primitive)** | **1,634 (4/4)** | **82** | **0.8243** | **3.79%** | **0.8376** | **10.33%** / **37.30%** | 96.17% | 0.0446 | **0.8384** | **11.25%** / **24.93%** | **0.02627** | **0.05968** | **60.8** |

**Key findings & honest limits on known geometry:**
- **Resolves Q3/e4's Ningguang Layer-2 regression:** Mask-only crown separation automatically triggered on Ningguang (`crown_separated_top = True`, estimating `z_crown_top = 1.7453 m` vs. GT `hair_main` top `1.742 m`, `3.3 mm` accuracy from 6 masks alone) while staying inactive (`False`) on both Lumine subsets. `Arm 4` improves Ningguang over both `Arm 2` and `Arm 3` across `Val2 IoU` (`+0.0376` / `+0.0352`), `Held11 IoU` (`+0.0303` / `+0.0268`), `Held8 IoU` (`+0.0252` / `+0.0224`), pooled and macro hole false-fill (`Held11` pooled `15.98%/24.45% → 10.33%`; `Held8` macro `30.88%/30.71% → 24.93%`), and `3D Sym RMS/H` (`0.02831/0.02847 → 0.02627`).
- **Unanimous validation-set selection without a separate structural gate:** Unlike `Q3/e4` (where `Arm 1` had higher `Val2 IoU` than `Arm 3` on Lumine), `Arm 4` achieves the highest `Val2 IoU` of **all four arms** — including `Arm 1` — on all three hairstyles (`0.8739`, `0.8302`, `0.8243`) while keeping `Val2` hole false-fill low (`14.6%`, `4.6%`, `3.8%`).
- **Long detached hanging locks (`Lumine full_hair`):** `Arm 4` automatically allocates 7 tapered locks and 2 volumetric masses (`1,606 T`), beating `Arm 1`, `Arm 2`, and `Arm 3` on `Held11 IoU` (`0.8553`), `Held8 IoU` (`0.8621`), `Held11` pooled/macro hole false-fill (`20.87% / 42.24%`), `Held11 Depth/H` (`0.0338`), and `3D Sym RMS/H` (`0.02738`).
- **Explicit trade-offs and open limits:**
  1. On `Lumine hair_cap`, adding 4 volumetric masses alongside 4 locks cuts 3D RMS/H (`0.03242 → 0.02900`, `-49.9%` vs. `Q3/e2`) and breaks `0.90` on `Held11 IoU` (`0.9017`), but increases `Held11` pooled hole false-fill from `3.89%` (`Arm 3`) to `10.35%` (`macro 27.35% → 32.51%`).
  2. **Elevated frontal `(0°, +25°)` view remains unfilled-hole limited** (`100.0%` on Lumine `hair_cap`, `72.7%` on Lumine `full_hair`, `96.2%` on Ningguang `upper_hair`), because from `+25°` above the brow, the single-layer back/crown shell projects directly behind the small upper opening.
  3. The arms share a `≤ 1,680 T` ceiling but differ in active controls (`14` to `85`) and runtime (`~17 s` to `~61 s` CPU). Named OBJ groups and inward/multi-hit proxies measure compositional representation, not physical head/cloth clearance or artist edit ergonomics.

## 3.5. Visual 3D comparison & failure-mode diagnosis (Model Hair vs. Generated Hair)

Quantitative IoU and 3D RMS/H tables alone hide concrete visual defects. Side-by-side 3D clay renders (ground-truth mesh in warm neutral clay, zero game textures; reconstructed arms color-coded by editable semantic primitive) and pixel-level error maps make both the gains and the remaining geometry flaws explicit:

![Figure 1: Lumine 3D Hair Comparison — Ground Truth vs. Nested Arms](figures/lumine_hair_3d_comparison.png)

![Figure 2: Ningguang High-Bun 3D Comparison — Ground Truth vs. Nested Arms](figures/ningguang_hair_3d_comparison.png)

![Figure 3: Diagnostic Silhouette, Hole-Fill, Signed Depth Error, and Elevated Frontal Failure Mode](figures/error_and_hole_diagnostics.png)

**Visual diagnosis exposed directly by 3D renders:**
- **Floating / detached volumetric masses (`Arm 4`):** Because the `80 T` volumetric mass primitive currently lacks a surface-attachment constraint to the cranial shell or parent locks, greedy silhouette optimization occasionally places small detached terracotta ellipsoids near lower cheek/lock tips (visible on Lumine `hair_cap`, Lumine `full_hair`, and Ningguang's lower side curtains) rather than smoothly rooted hair volume.
- **High-bun shape fidelity on Ningguang:** `Arm 4` accurately isolates the cranial dome (`z_crown_top = 1.7453 m` vs. GT `1.742 m`, dashed blue line) and recovers the upper bun mass where `Arm 3` failed with drooping locks, but a single ellipsoid knob still under-represents the wide bow-shaped chignon silhouette.
- **Elevated frontal `(0°, +25°)` failure mode:** In the rightmost red-bordered column of Figure 3, looking downward at `+25°` projects the single-layer back/nape shell directly behind the small upper brow opening (`72.7%–100.0%` hole false-fill).

## 4. Corrected prospective generated-sheet comparison (`efb09d6` protocol)

To avoid the camera-handoff and in-sample evaluation bugs audited in commit `efb09d6`, `run_ai_hair_demo.py` adopts the exact prospective same-sheet holdout protocol (`FIT_PANELS = [0, 1, 2, 4, 5, 7]`, `HELD_PANELS = [3, 6]` withheld from all geometry fits, reading actual `Q1/e4` `audit_status == "VALID"`, `estimated_yaw`, and `estimated_dx`, and scoring both common held gauges). Complete receipt: [`corrected-sheet-receipt.json`](corrected-sheet-receipt.json).

| Public AI Sheet (Q1 conflicts) | Gauge | `Arm 3` Raw (6 fit) | `Arm 3` Clean Nom | `Arm 3` Clean Est | `Arm 4` Raw (6 fit) | `Arm 4` Clean Nom | `Arm 4` Clean Est |
|---|---|---:|---:|---:|---:|---:|---:|
| `manju_head_hair` (`[5, 7]`, 4 clean) | nominal | 0.87218 | 0.84352 | 0.85281 | **0.87437** | 0.83819 | 0.84919 |
| `manju_head_hair` (`[5, 7]`, 4 clean) | estimated | 0.87022 | 0.84366 | 0.85309 | **0.87275** | 0.83819 | 0.84988 |
| `lumine_ai_head_hair` (`[7]`, 5 clean) | nominal | **0.87239** | 0.80966 | 0.79879 | **0.87239** | 0.81174 | **0.82807** |
| `lumine_ai_head_hair` (`[7]`, 5 clean) | estimated | **0.88124** | 0.81006 | 0.79946 | **0.88124** | 0.81174 | **0.83049** |
| `pilot_head_hair` (`[1, 2, 3]*`, 4 clean) | nominal | **0.87367** | 0.81315 | 0.76552 | **0.87367** | 0.81315 | 0.76164 |
| `pilot_head_hair` (`[1, 2, 3]*`, 4 clean) | estimated | 0.80997 | 0.82507 | 0.84678 | 0.80997 | 0.82507 | **0.84990** |

*\*Note on `pilot_head_hair`: held panel `3` is itself flagged as a conflict by `Q1/e4`, explaining why the `estimated` and `nominal` gauges move in opposite directions.*

**Honest generated-sheet takeaway:**
- Under matched clean-view + `Q1/e4` camera estimates, `Arm 4` substantially outperforms `Arm 3` on `lumine_ai_head_hair` (`+0.02928` nominal, `+0.03103` estimated, turning the offset handoff from negative to positive: `0.81174 → 0.83049`) and edges `Arm 3` on `pilot_head_hair` estimated gauge (`0.84990` vs `0.84678`, `+0.03993` over raw nominal), while trailing `Arm 3` slightly on `manju_head_hair` (`0.84988` vs `0.85309`).
- Consistent with `efb09d6`, dropping flagged panels on un-segmented full-head silhouettes reduces training view count (`6 → 4–5`) and leaves `clean` arms below 6-view `raw_nominal` on `manju` and `lumine_ai`. Because these sheets contain full head silhouettes (solid faces filling the interior window) without 3D ground truth, **2D hair-vs-face semantic segmentation** (tracked in [Issue #2](https://github.com/realTaki/Animaker/issues/2) Job 1) remains a prerequisite for testing open-front compositional hair directly on generated character sheets.

![Figure 4: Public AI Character Sheets vs. Arm 4 Reconstructed 3D Meshes](figures/public_ai_sheets_vs_3d.png)

![Figure 5: Q3/e5 Quantitative Metrics Summary](q3_e5_summary.png)

## 5. Provenance, receipts & reproduction

- Frozen solver: [`compositional_hair.py`](compositional_hair.py) (SHA256 `ee22a09eb81529191a4c90b787c163dfd29c62a8cdc8c890cec041a193870579`).
- Known-geometry aggregate receipt: [`actual-summary.json`](actual-summary.json) (aggregate & per-view scalars only; zero copyrighted game geometry, textures, or raw renders).
- Corrected prospective generated-sheet receipt: [`corrected-sheet-receipt.json`](corrected-sheet-receipt.json).
- Public CLI & unit tests (pure CPU, zero private assets):
  ```bash
  python3 -m unittest discover -s researches/Q3/e5 -p 'test_*.py' -v
  jupyter execute --timeout=300 --output=experiment-replay researches/Q3/e5/experiment.ipynb
  python3 researches/Q3/e5/run_ai_hair_demo.py --output-dir /tmp/q3-e5-replay
  ```
