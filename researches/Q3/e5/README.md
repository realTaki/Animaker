# Q3/e5 — Multi-primitive compositional editable hair (crown-top separation + competing volumetric masses and tapered locks)

**Current study: [experiment notebook](experiment.ipynb).** Open the executed notebook to inspect the deterministic known-geometry replay proof, 3D model-vs-generated hair renders, Ningguang mechanism ablation, and the archived author `efb09d6` AI-sheet proof alongside an independently executed current-layout replay, whose strict discrepancy is reported separately.

**Status: experimental research scaffold (NOT a default production hairstyle solver).** Across three known-geometry reference hair subsets (Lumine `hair_cap`, Lumine `full_hair`, and Ningguang `upper_hair`) under a shared `≤ 1,680 T` ceiling (with differing active triangle counts, controls, and compute across arms), the **Arm 4 package** (crown-top separation + 3D residual proposals + sculpted volumetric masses + tapered locks) improves `Val2 IoU`, `Held11 IoU`, `Held8 IoU`, and `3D Sym RMS/H` over Arms 1–3 on all three subsets, and the retrospective Ningguang switch comparison finds that the tested joint package improves 3D surface error (`0.02627`) and hole false-fill (`10.33%`) relative to the tested isolated packages, without establishing component necessity. However, `Arm 4` degrades hole false-fill on Lumine `hair_cap` (`3.89% → 10.35%`), exhibits detached/floating volumetric masses near lower lock tips, retains `72.7%–100.0%` elevated frontal `(0°, +25°)` hole false-fill, and remains prerequisite-blocked on un-segmented full-head AI sheets (`0 px` interior holes).

## 1. Scientific question & package-level comparison framing

In [Q3/e4](../e4/experiment.ipynb), Layer 1 (`open-front arched shell + smooth lower nape inner lining`) reduced 3D surface error and pooled hole false-fill on both Lumine `hair_cap` and Ningguang `upper_hair`, whereas Layer 2 (`tapered hanging ribbon locks`) improved Lumine but degraded Ningguang (`Held11 IoU 0.8280 → 0.8065`, `3D RMS/H 0.02590 → 0.03182`).

`Q3/e5` tests a **package-level upgrade (`Arm 4`)** against strictly nested Layer-1 baselines (`Arms 2–3` sharing the exact `15×34` shell + `152 T` nape = `1,138 T` grid) under a common `≤ 1,680 T` ceiling:
- **Important comparison caveat:** The four arms share a `1,680 T` upper ceiling, **not** matched active triangle counts, control counts (`14` to `85`), or optimization compute (`~16 s` to `~61 s` CPU). `Arm 4` simultaneously changes cranial apex selection (`z_crown_top`), 3D residual proposal seeding, volumetric mass primitives (`80 T`, 9 controls), active degrees of freedom, and evaluation budget. We therefore report the primary four-arm sweep as a **package-level comparison**, and provide a retrospective switch comparison on Ningguang `upper_hair` in Section 3D to investigate possible contributions.

## 2. Frozen solver behavior & exact implementation notes

The frozen solver [`compositional_hair.py`](compositional_hair.py) (SHA256 `ee22a09eb81529191a4c90b787c163dfd29c62a8cdc8c890cec041a193870579`) is preserved byte-for-byte from the original study. Reviewers and future authors should note three exact implementation behaviors that are narrower than high-level geometric intuitions:

1. **Crown-top separation only (lower core-hem separation is NOT active):** Although the docstring of `build_radial_shell_mesh` (line 332) mentions `z_hull_hem_core`, the actual frozen code always reads `env["z_hull_hem"]` (line 347) and hardcodes `"crown_separated_bot": False` (line 1021). Lower-hem clipping was tested during `Fit6 + Val2` development and rejected because it degraded Ningguang `Fit6` hole fill (`0.158 → 0.318`) and Lumine `full_hair` `Val2 IoU` (`0.8172 → 0.8133`). Only upper crown-top separation (`z_crown_top`, triggered when 6-view filled hull occupancy drops `< 0.50` by `≥ 0.05 H` below `z_top`) is active in this study. Any future lower-core hem separation will be evaluated as a separate explicitly recorded candidate.
2. **Front face-window check is a seed-center heuristic, NOT a hard geometric clearance constraint:** In `propose_3d_residual_primitives` (lines 726–747), only the *initial* voxel-component centroid `(c_x, c_y, c_z)` of a volumetric mass candidate is filtered outside the front face window. Subsequent coordinate optimization (lines 903–927) and joint polish (lines 950–965) accept center/radius updates purely by Fit6 loss without enforcing a volume-footprint clearance gate. Consequently, a mass seeded outside the face window can expand into or across the opening during optimization — a plausible contributor to why `Arm 4` increases Lumine `hair_cap` `Held11` pooled hole false-fill from `3.89%` (`Arm 3`) to `10.35%`.
3. **3D residual proposals fall back from `≥ 2` views to `≥ 1` view:** In `propose_3d_residual_primitives` (lines 702–704), the voxel grid first tests `in_gt & (res_cnt >= 2)` (genuine multi-view residual triangulation), but falls back to `in_gt & (res_cnt >= 1)` whenever fewer than 6 voxels pass. Thus not every volumetric mass or 3D lock proposal is genuinely multi-view triangulated; single-view residual proposals and the absent attachment constraint are plausible contributors to the observed floating ellipsoids. The study does not attribute each offending primitive to a specific seed or polish step.

## 3. Known-geometry evaluation & deterministic replay proof (`640×640`)

Known-model fitting receives fixed controlled camera calibration (target and scale computed from each exact reference subset’s 3D bounding box) and six observed masks. The solver does not fit against the reference surface directly. This is a controlled mask-only fit given calibration, not automatic recovery of metric cameras or scale.

All known-geometry numbers in [`actual-summary.json`](actual-summary.json) are now backed by the archived original executable driver [`run_known_geometry_eval.py`](run_known_geometry_eval.py), FBX loader/metrics module [`hjt_eval_kit.py`](hjt_eval_kit.py), figure renderer [`render_figures.py`](render_figures.py), and strict verifier [`verify_replay.py`](verify_replay.py). Private third-party game-model FBX files remain strictly outside Git per [`docs/licensing-and-provenance.md`](../../../docs/licensing-and-provenance.md), with exact SHA256 checksums, byte sizes, subset selectors, bounding-box targets/scales, camera splits, and `seed=42` pinned in [`external-input-identities.json`](external-input-identities.json).

- **Author’s archived deterministic replay proof ([`known-geometry-replay-proof.json`](known-geometry-replay-proof.json), not a fresh known-model re-fit in this notebook):** Re-executing `run_known_geometry_eval.py` from scratch on the verified external Lumine (`4ff5fbe1...`, `1,217,168 B`) and Ningguang (`f0fe5bcc...`, `1,286,784 B`) FBX files reproduced **`1166` exact discrete fields** and **`1897` floating-point metrics** across all 3 subsets × 4 arms with **`max_abs_diff = 0.0`** (excluding `runtime_sec` / `total_wall_sec`; wall time `243.88 s`).

### 3A. Lumine (`10000007`) `hair_cap` (`1,702 T`, `H = 0.27488 m`, bob + bangs)

| Arm | Tris (M/L) | Controls | Val2 IoU ↑ | Val2 HF (pool) ↓ | **Held11 IoU ↑** | **Held11 HF pool / macro ↓** | **(0°,+25°) HF ↓** | **Held11 Depth/H ↓** | **Held8 IoU ↑** | **Held8 HF pool / macro ↓** | **3D Sym RMS/H ↓** | **3D P95/H ↓** | CPU (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Q3/e2` Fixed-hem (published) | 1,680 | 16 | 0.7129 | 91.79% | 0.8161 | 99.99% / — | — | 0.0749 | — | — | 0.05788 | — | — |
| Arm 1 (Radial closed) | 1,260 (0/0) | 14 | 0.8685 | 100.00% | 0.8862 | 100.00% / 100.00% | 100.00% | 0.0489 | 0.8990 | 100.00% / 100.00% | 0.04222 | 0.09279 | 17.7 |
| Arm 2 (Arched shell) | 1,138 (0/0) | 18 | 0.8149 | 1.73% | 0.8654 | 2.00% / 25.55% | 100.00% | 0.0461 | 0.8755 | 10.64% / 64.25% | 0.03583 | 0.07579 | 18.5 |
| Arm 3 (Ribbon only) | 1,270 (0/3) | 39 | 0.8411 | 6.68% | 0.8822 | 3.89% / 27.35% | 100.00% | 0.0428 | 0.8878 | 11.66% / 66.09% | 0.03242 | 0.06857 | 27.8 |
| **Arm 4 (Multi-primitive)** | **1,634 (4/4)** | **82** | **0.8739** | 14.56% | **0.9017** | 10.35% / 32.51% | 100.00% | 0.0414 | **0.9061** | 16.54% / 73.51% | **0.02900** | 0.06030 | 58.3 |

### 3B. Lumine (`10000007`) `full_hair` (`2,073 T`, `H = 0.36391 m`, `hair_cap + side_lock_1 + side_lock_2`)

| Arm | Tris (M/L) | Controls | Val2 IoU ↑ | Val2 HF (pool) ↓ | **Held11 IoU ↑** | **Held11 HF pool / macro ↓** | **(0°,+25°) HF ↓** | **Held11 Depth/H ↓** | **Held8 IoU ↑** | **Held8 HF pool / macro ↓** | **3D Sym RMS/H ↓** | **3D P95/H ↓** | CPU (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm 1 (Radial closed) | 1,260 (0/0) | 14 | 0.8210 | 100.00% | 0.8101 | 97.31% / 97.32% | 99.59% | 0.0440 | 0.8202 | 98.79% / 82.89% | 0.04135 | 0.10023 | 18.2 |
| Arm 2 (Arched shell) | 1,138 (0/0) | 18 | 0.7694 | 11.00% | 0.7844 | 24.07% / 45.71% | 72.73% | 0.0407 | 0.8001 | 14.86% / 65.66% | 0.03647 | 0.08045 | 17.5 |
| Arm 3 (Ribbon only) | 1,490 (0/8) | 74 | 0.8174 | 4.70% | 0.8477 | 22.75% / 43.70% | 72.87% | 0.0345 | 0.8566 | 14.17% / 60.88% | 0.02740 | 0.05970 | 36.4 |
| **Arm 4 (Multi-primitive)** | **1,606 (2/7)** | **85** | **0.8302** | 4.58% | **0.8553** | 20.87% / 42.24% | 72.73% | 0.0338 | **0.8621** | 13.12% / 61.65% | **0.02738** | 0.05981 | 59.7 |

### 3C. Ningguang (`10000027`) `upper_hair` (`2,396 T`, `H = 0.44800 m`, `hair_main[z≥1.36] + hair_bun`, zero retuning)

| Arm | Tris (M/L) | Controls | Val2 IoU ↑ | Val2 HF (pool) ↓ | **Held11 IoU ↑** | **Held11 HF pool / macro ↓** | **(0°,+25°) HF ↓** | **Held11 Depth/H ↓** | **Held8 IoU ↑** | **Held8 HF pool / macro ↓** | **3D Sym RMS/H ↓** | **3D P95/H ↓** | CPU (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm 1 (Radial closed) | 1,260 (0/0) | 14 | 0.7950 | 63.36% | 0.8170 | 57.20% / 62.11% | 50.70% | 0.0464 | 0.8205 | 60.83% / 68.37% | 0.03082 | 0.07022 | 16.2 |
| Arm 2 (Arched shell) | 1,138 (0/0) | 18 | 0.7867 | 12.68% | 0.8073 | 15.98% / 38.12% | 96.25% | 0.0438 | 0.8132 | 18.32% / 30.88% | 0.02831 | 0.06077 | 21.0 |
| Arm 3 (Ribbon only) | 1,402 (0/6) | 60 | 0.7891 | 24.39% | 0.8108 | 24.45% / 52.22% | 96.48% | 0.0557 | 0.8160 | 24.62% / 30.71% | 0.02847 | 0.06397 | 34.3 |
| **Arm 4 (Multi-primitive)** | **1,634 (4/4)** | **82** | **0.8243** | 3.85% | **0.8376** | 10.33% / 37.30% | 96.17% | 0.0446 | **0.8384** | 11.25% / 24.93% | **0.02627** | 0.05968 | 60.8 |

### 3D. Retrospective mechanism-switch comparison on Ningguang `upper_hair` (`ablation_ningguang_mechanisms.py`)

To probe possible contributors to the observed Ningguang result without modifying the frozen solver hash, [`ablation_ningguang_mechanisms.py`](ablation_ningguang_mechanisms.py) evaluates factorized `(crown_sep, use_3d_lock_seeds, allow_mass)` switches under the identical `≤ 1,680 T` ceiling and `640×640` + 3D evaluation protocol (checking the endpoint triangle count, evaluation calls, Held11 IoU and RMS against `actual-summary.json`; this checks selected metrics, not identical meshes; receipt [`ningguang-mechanism-ablation.json`](ningguang-mechanism-ablation.json)):

| Variant (`crown_sep`, `3d_lock_seeds`, `allow_mass`) | Tris (M/L) | Controls | Val2 IoU ↑ | Val2 HF ↓ | Held11 IoU ↑ | Held11 HF pool / macro ↓ | Held8 IoU ↑ | 3D Sym RMS/H ↓ | 3D P95/H ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm 3 baseline (`crown=F, 3D-lock=F, mass=F`) | 1,402 (0/6) | 60 | 0.7891 | 24.39% | 0.8108 | 24.45% / 52.22% | 0.8160 | 0.02847 | 0.06397 |
| Crown-only (`crown=T, 3D-lock=F, mass=F`) | 1,314 (0/4) | 46 | 0.7934 | 9.88% | 0.7975 | 15.38% / 28.94% | 0.8066 | 0.03271 | 0.07140 |
| Crown + 3D lock seeds (`crown=T, 3D-lock=T, mass=F`) | 1,314 (0/4) | 46 | 0.7934 | 9.88% | 0.7975 | 15.38% / 28.94% | 0.8066 | 0.03271 | 0.07140 |
| Mass-only (`crown=F, 3D-lock=T, mass=T`) | 1,678 (4/5) | 89 | 0.8238 | 13.12% | 0.8399 | 20.89% / 39.63% | 0.8399 | 0.02902 | 0.06116 |
| **Arm 4 package (`crown=T, 3D-lock=T, mass=T`)** | 1,634 (4/4) | 82 | 0.8243 | 3.85% | 0.8376 | 10.33% / 37.30% | 0.8384 | 0.02627 | 0.05968 |

**Retrospective package finding:** the same already inspected held views were used. The five variants have 1,314–1,678 active triangles, 46–89 controls and 772–2,976 evaluation calls. The crown-off/3D-seeds-on/mass-off combination is missing; neither a matched active-budget contrast nor a complete fixed-seed factorial is available. The following are case-specific package results, not proof of individual causal necessity.
- **Crown-only (`ablation_crown_only`) fails on its own:** Lowering the shell apex to `z_crown_top` without a volumetric mass primitive removes the stretched dome over the bun while 44 T hanging ribbons cannot replace it, degrading `Held11 IoU` (`0.8108 → 0.7975`) and `3D Sym RMS/H` (`0.02847 → 0.03271`), although pooled hole fill improves (`24.45% → 15.38%`). Enabling 3D lock seeds in the crown-on/no-mass variant (`ablation_crown_3dlocks`) gives matching recorded scientific metrics on this subset.
- **Mass + 3D lock seeds, no crown separation (`ablation_mass_only`) lifts silhouette IoU (`0.8399`) but fails to fix 3D error or hole fill:** Without crown-top separation, the cranial shell remains stretched into the high bun; adding 4 volumetric masses + 5 locks (`1,678 T`, `89 ctrl`) achieves high silhouette IoU (`0.8399`) but *worsens* `3D Sym RMS/H` (`0.02902`, worse than both `Arm 2` `0.02831` and `Arm 3` `0.02847`) and leaves `Held11` pooled hole fill at `20.89%`.
- **Joint package (`Arm 4`):** Combining crown-top separation with volumetric masses retains the high silhouette IoU (`0.8376`) while dropping `3D Sym RMS/H` by `-9.5%` vs. mass-only (`0.02902 → 0.02627`), halving `Held11` pooled hole fill (`20.89% → 10.33%`), and using fewer triangles/controls (`1,634 T / 82 ctrl` vs. `1,678 T / 89 ctrl`).

## 4. Visual 3D comparison, failure modes & production acceptance gate

![Figure 1: Lumine 3D Hair Comparison — Ground Truth vs. Nested Arms](figures/lumine_hair_3d_comparison.png)

![Figure 2: Ningguang High-Bun 3D Comparison — Ground Truth vs. Nested Arms](figures/ningguang_hair_3d_comparison.png)

![Figure 3: Diagnostic Silhouette, Hole-Fill, and Elevated (0°, +25°) Failure Mode](figures/error_and_hole_diagnostics.png)

**Visual diagnosis & required production acceptance gate:**
1. **Floating / detached volumetric masses (`Arm 4`):** Small detached terracotta ellipsoids are visible near lower cheek/lock tips on all three subsets. The absent attachment constraint and permitted one-view fallback are plausible contributors.
2. **Lumine `hair_cap` hole-fill regression (`3.89% → 10.35%`):** Arm 4 exhibits false-fill on the open face arch. The seed-center-only filter is a plausible reason; this study did not establish exact attribution from each volume footprint.
3. **Elevated frontal `(0°, +25°)` single-layer limitation:** Across all three subsets, looking down at `+25°` projects the single-layer back/nape shell behind the small upper brow opening (`72.73%–100.00%` hole false-fill).
4. **Production acceptance gate (why `Q3/e5` stays an experimental scaffold):** Highest silhouette IoU alone is insufficient for production hair generation. Promotion to a default hairstyle representation requires passing explicit checks for **(a) physical root/shell anchoring** (zero detached floating components), **(b) geometric clearance & collision/visible-gap checks** (including hard post-optimization face-window clearance), and **(c) held oblique and elevated visual inspection** alongside 3D surface metrics.

## 5. Corrected public AI-sheet geometry-holdout comparison (`efb09d6` protocol)

[`run_ai_hair_demo.py`](run_ai_hair_demo.py) (SHA256 `f809ba4239ececbd337d912dd124817b6f34c6da077f009a0a7d3079606e466e`, preserved unmodified) executes the `efb09d6` protocol: full-sheet `Q1/e4` camera audit (transductive same-sheet camera estimation, honoring `audit_status == "VALID"`), strict geometry holdout on panels `[3, 6]`, and scoring across both common held gauges (`nominal` and `estimated`). Receipt: [`corrected-sheet-receipt.json`](corrected-sheet-receipt.json). The current-layout [replay adapter](replay_ai.py) calls the frozen runner’s comparison and exact Q1 camera audit, resolving the immutable historical source identities to their byte-identical current tasks/ paths. It does not create a scratch/ tree or modify the runner/solver. It validates all three sources before fitting; the CLI fails on a missing or changed input, while the notebook explicitly displays all archived rows only when any source is missing. A mismatched hash is a hard error in both. The notebook’s live figures are labeled verified only after complete numerical replay.

**Historical versus current reproducibility:** the original author’s executed notebook reported 581 exact and 378 floating fields at zero drift. An independent actual replay using the current tasks/ layout on PHX evaluated all three sheets, but failed the unchanged 1e-12 numerical gate. The first mismatch was Lumine Arm 3 clean camera-estimated, estimated held mean IoU 0.7991040239531824 vs archived 0.7994618423492568. All input, frozen solver/runner and auditor hashes match. A separate cheap camera-only readback found Manju’s excluded conflict panel 7 yaw 40° vs archived 42°, all other camera-plan fields matching; Lumine/Pilot camera plans match exactly. The Lumine metric change therefore is not explained by an altered camera plan. Current dependencies match the repository pins (NumPy 2.3.5, SciPy 1.17.0, OpenCV 4.11, Pillow 13.0.0); current Python 3.14.4/aarch64 differs from historical notebook metadata Python 3.12.16, but original build/architecture/thread and normalized mask hashes were not archived. Exact upstream cause remains unresolved. One instrumented identical repeat recorded the complete [actual current receipt](current-layout-ai-receipt.json) before strict comparison. Its status is **DRIFT**; the [current-layout replay proof](current-layout-replay-proof.json) reports every discrepancy, while the two original scientific receipts and thresholds remain unchanged.

**Historical author receipt values (the notebook labels the current replay separately):**

| Public AI Sheet (Q1 conflicts) | Common Held Gauge | `Arm 3` Raw (6 fit) | `Arm 3` Clean Nom | `Arm 3` Clean Est | `Arm 4` Raw (6 fit) | `Arm 4` Clean Nom | `Arm 4` Clean Est |
|---|---|---:|---:|---:|---:|---:|---:|
| `manju_head_hair` (`[5, 7]`, 4 clean) | nominal | 0.87218 | 0.84352 | 0.85281 | 0.87437 | 0.83819 | 0.84919 |
| `manju_head_hair` (`[5, 7]`, 4 clean) | estimated | 0.87022 | 0.84366 | 0.85309 | 0.87275 | 0.83819 | 0.84988 |
| `lumine_ai_head_hair` (`[7]`, 5 clean) | nominal | 0.87239 | 0.80966 | 0.79879 | 0.87239 | 0.81174 | 0.82807 |
| `lumine_ai_head_hair` (`[7]`, 5 clean) | estimated | 0.88124 | 0.81006 | 0.79946 | 0.88124 | 0.81174 | 0.83049 |
| `pilot_head_hair` (`[1, 2, 3]*`, 4 clean) | nominal | 0.87367 | 0.81315 | 0.76552 | 0.87367 | 0.81315 | 0.76164 |
| `pilot_head_hair` (`[1, 2, 3]*`, 4 clean) | estimated | 0.80997 | 0.82507 | 0.84678 | 0.80997 | 0.82507 | 0.84990 |

*\*Note on `pilot_head_hair`: held panel `3` is itself flagged as a conflict by `Q1/e4`, so the `nominal` and `estimated` gauges move in opposite directions. Keep comparisons strictly within the same common gauge.*

**Honest same-gauge takeaways & limitations:**
- **Within-gauge comparisons only:** Under clean views + `Q1/e4` camera estimates, `Arm 4` improves over `Arm 3` on `lumine_ai_head_hair` (`+0.02928` in the nominal gauge: `0.79879 → 0.82807`; `+0.03103` in the estimated gauge: `0.79946 → 0.83049`), edges `Arm 3` on `pilot_head_hair` in the estimated gauge (`0.84990` vs. `0.84678`, which is `+0.03993` over `raw_nominal` *evaluated in the same estimated gauge*, `0.80997` — not a cross-gauge gain over raw nominal's `0.87367` nominal-gauge score), and trails `Arm 3` slightly on `manju_head_hair` (`0.84988` vs. `0.85309` estimated; `0.84919` vs. `0.85281` nominal).
- **Disclosed scope limits:** (1) All 8 panels participate in the `Q1/e4` camera audit (transductive same-sheet audit; only geometry fitting holds out `[3, 6]`). (2) Dropping conflict panels reduces training view count (`6 → 4–5`), leaving clean arms below 6-view `raw_nominal` on `manju` and `lumine_ai` within both gauges. (3) All three public AI sheets contain full-head silhouettes (`0 px` interior holes because the solid face fills the front arch); **2D hair-vs-face semantic segmentation** ([Issue #2](https://github.com/realTaki/Animaker/issues/2) Job 1) remains a prerequisite for testing open-front hair reconstruction directly on generated character sheets.

![Figure 4: Q3/e5 Known-Geometry Quantitative Metrics Summary](q3_e5_summary.png)

## 6. Provenance, verification & reproduction

- **Frozen solver (unmodified):** [`compositional_hair.py`](compositional_hair.py) — SHA256 `ee22a09eb81529191a4c90b787c163dfd29c62a8cdc8c890cec041a193870579`
- **Public AI runner (unmodified):** [`run_ai_hair_demo.py`](run_ai_hair_demo.py) — SHA256 `f809ba4239ececbd337d912dd124817b6f34c6da077f009a0a7d3079606e466e`
- **Known-geometry driver & loader:** [`run_known_geometry_eval.py`](run_known_geometry_eval.py), [`hjt_eval_kit.py`](hjt_eval_kit.py), [`render_figures.py`](render_figures.py)
- **Current-layout adapter, strict replay verifier & retrospective ablation:** [`replay_ai.py`](replay_ai.py), [`replay_inputs.py`](replay_inputs.py), [`verify_replay.py`](verify_replay.py), [`ablation_ningguang_mechanisms.py`](ablation_ningguang_mechanisms.py)
- **Receipts:** [`external-input-identities.json`](external-input-identities.json), [`actual-summary.json`](actual-summary.json), [`known-geometry-replay-proof.json`](known-geometry-replay-proof.json), [`ningguang-mechanism-ablation.json`](ningguang-mechanism-ablation.json), [`corrected-sheet-receipt.json`](corrected-sheet-receipt.json)

### Public reproduction commands (zero private assets)

```bash
python -m pip install -r base/qa/requirements.txt -r researches/requirements-notebook.txt
python3 -m unittest discover -s researches/Q3/e5 -p 'test_*.py' -v

# Execute the full notebook (public AI replay is split into 3 per-sheet cells of ~65-95 s each;
# historical author total ~230 s; current run longer; --timeout=900 provides per-cell headroom):
jupyter execute --timeout=900 --output=experiment-replay researches/Q3/e5/experiment.ipynb

# Or run the public AI-sheet CLI directly and verify every metric against corrected-sheet-receipt.json:
python3 researches/Q3/e5/replay_ai.py --output-dir /tmp/q3-e5-ai-replay
python3 researches/Q3/e5/verify_replay.py --mode ai --live /tmp/q3-e5-ai-replay/receipt.json
```

### Known-geometry reproduction commands (requires external private HJT FBX files)

```bash
python3 researches/Q3/e5/run_known_geometry_eval.py \
  --lumine-fbx /path/to/Avatar_Girl_Sword_PlayerGirl.fbx \
  --ningguang-fbx /path/to/Avatar_Lady_Catalyst_Ningguang.fbx \
  --output-dir /tmp/q3-e5-known-replay \
  --verify-against researches/Q3/e5/actual-summary.json \
  --save-meshes

python3 researches/Q3/e5/render_figures.py \
  --mesh-cache /tmp/q3-e5-known-replay/meshes_cache.pkl \
  --summary-json /tmp/q3-e5-known-replay/replayed-summary.json \
  --output-dir /tmp/q3-e5-known-replay/figures

python3 researches/Q3/e5/ablation_ningguang_mechanisms.py \
  --ningguang-fbx /path/to/Avatar_Lady_Catalyst_Ningguang.fbx \
  --output /tmp/q3-e5-known-replay/ningguang-mechanism-ablation.json
```
