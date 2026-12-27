# Q3/e4 — Compositional layered editable hair (open-front arched shell, nape inner lining, and residual-driven bangs locks)

**Status:** Two actual reference-part reconstructions show that an open-front shell and lining reduce pooled hole false-fill and sampled surface error relative to a radial cap. The generated-sheet pipeline had a camera handoff bug; the original scores remain historical (§5). Whole-hair assembly and editable physical geometry remain to be validated.

## 1. Scientific question & hypothesis

In [Q3/e2](../e2/README.md), both matched-budget (`1,680 T`, 16-control) single-valued radial disk models failed on Lumine `hair_cap` (`1,702 T`), filling **99.9947%** of meaningful held interior face-window holes while yielding `Held11 IoU = 0.81609 / 0.81749`, `3D RMS/H = 0.05788 / 0.06287`, and `Held depth MAE/H = 0.07487 / 0.08109`. Posterior source geometry auditing showed two structural obstructions that no single-valued outward radial graph can represent: ~19–20% of the source triangle area is oriented radially inward (lower back-hair nape lining visible below the chin), and ~21.5–29.7% of source-hit radial directions have multiple distinct surface intersections (hanging bangs overlapping the open face window and rear shell).

**Hypothesis (`Q3/e4`).** Within the same `≤ 1,680 T` triangle budget, using **only the 6 level orthographic masks and camera poses** on pure CPU (zero 3D source geometry, zero hidden depth, zero landmark oracle), decomposing the hair asset into two physically grounded editable layers:

1. **Layer 1A + 1B (Open-Front Arched Cranial Shell + Smooth Lower Nape Inner-Skirt Lining):** An outward-facing cranial shell initialized from the *filled* 6-view visual hull (preventing the front face window from carving a tunnel through the back hair) with an explicit parametric forehead arch, paired with an inset inward-facing lower nape inner lining capped sharply at the main connected face-window floor (`z_hole_bot`);
2. **Layer 2 (`K` Editable 3D Tapered Hair Locks):** Residual-driven, cambered 3D tapered locks (`44 T` each, 7 artist controls per lock: root azimuth, root height, drop length, lateral sweep, mid-bow, root width, tip flare) added greedily from uncovered multi-view residual foreground blobs via incremental mask caching (~25× faster than full-mesh re-rasterization) under a hole-aware objective;

simultaneously eliminates the held face-window hole false-fill wall, substantially reduces sealed 3D symmetric surface RMS/H and held depth MAE/H, and exports artist-editable named mesh parts (`cranial_shell`, `nape_inner_lining`, `hair_lock_01..K`).

## 2. Recorded protocol & three arms under a common triangle ceiling

The recorded comparison fits from **6 level orthographic masks** (`0°, ±45°, ±90°, 180°` at `128×128`), reports validation on separate angles, and enforces `T ≤ 1,680`:

- **Arm 1 (`arm1_radial_closed`, 1,260 T, 14 controls):** Single-valued outward radial cap initialized from the filled 6-view visual hull (Q3/e2 topological class control).
- **Arm 2 (`arm2_arched_shell`, 1,268 T, 18 controls):** Layer 1A open-front arched cranial shell (`1,116 T`) + Layer 1B smooth inward-facing lower nape inner lining (`152 T`).
- **Arm 3 (`arm3_compositional`, ≤ 1,446 T, `18 + 7K` controls):** Layer 1A (`986 T`) + Layer 1B (`152 T`) + up to 7 residual-driven editable 3D locks (`44 T` each).

Frozen solver (`compositional_hair.py`, SHA256 `b5bf4fa66633600e7bcae60c440584a3e3aaecab129cc24ee20b2c755e1f87f5`) was frozen solely on Lumine's 6 fit + 2 elevated validation views `(45, -25), (-90, +25)`, then reportedly evaluated at full **`640×640`** across:
- `Val2`: `[(45,-25), (-90,+25)]` (exact Q3/e2 validation split),
- `Held11`: `[(±22.5,0), (±67.5,0), (±112.5,0), (±157.5,0), (0,25), (0,-25), (180,25)]`,
- `Held8` (oblique elevated): `[(15,20), (-15,-20), (75,-15), (-75,15), (135,20), (-135,-20), (165,-10), (-165,10)]` (previously recorded `references/hjt/experiments.md` angle set),
- Sealed 3D symmetric surface distance (`15,000` area-weighted points/mesh normalized by source-part height `H_part`), and posterior structural census (inward-facing triangle area % and multi-hit radial ray %).

## 3. Recorded known-geometry evidence — Lumine (`10000007`) `hair_cap` (`1,702 T`, `H = 0.27488 m`)

| Candidate / Arm | Triangles (shell/nape/locks) | Editable Parts | Val2 IoU ↑ | Val2 Hole Fill ↓ | **Held11 IoU ↑** | **Held11 Hole Fill ↓** | **Held11 Depth MAE/H ↓** | **Held8 IoU ↑** | **Held8 Hole Fill ↓** | **Held8 Depth MAE/H ↓** | **3D Sym RMS/H ↓** | **3D P95/H ↓** | Inward Area % | Multi-Hit Ray % | CPU Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *GT Lumine `hair_cap`* | *1,702* | — | — | — | — | — | — | — | — | — | — | — | *19.25%* | *21.54%* | — |
| `Q3/e2` Fixed hem (published) | 1,680 | 1 | 0.7129 | 91.79% | 0.8161 | 99.99% | 0.0749 | — | — | — | 0.05788 | — | ~0% | 0.0% | — |
| `Q3/e2` Variable hem (published) | 1,680 | 1 | 0.7054 | 85.00% | 0.8175 | 99.99% | 0.0811 | — | — | — | 0.06287 | — | ~0% | 0.0% | — |
| `Q3/e4` Arm 1 (Closed radial) | 1,260 (1260/0/0) | 1 | 0.8675 | 100.00% | 0.8859 | 100.00% | 0.0494 | 0.8985 | 100.00% | 0.0484 | 0.04190 | 0.09259 | 0.2% | 0.0% | 17.2 |
| `Q3/e4` Arm 2 (Arch + Nape) | 1,268 (1116/152/0) | 2 | 0.8273 | 1.63% | 0.8659 | **2.93%** | 0.0472 | 0.8738 | **10.98%** | 0.0473 | 0.03740 | 0.07832 | 15.7% | 13.4% | 22.2 |
| **`Q3/e4` Arm 3 (Compositional, reported selection)** | **1,402 (986/152/6)** | **8** | **0.8597** | **0.94%** | **0.8928** | **4.69%** | **0.0379** | **0.8935** | **12.44%** | **0.0371** | **0.03001** | **0.06535** | **17.8%** | **14.5%** | **34.7** |

**Key Lumine takeaways:**
- **Breaks the Q3/e2 topological wall:** Held11 meaningful hole false-fill drops from **99.99% → 4.69%** (`-95.3 percentage points`, 21× reduction), and Val2 hole false-fill drops from **91.79% / 85.00% → 0.94%**.
- **Simultaneous 3D geometry leap:** 3D symmetric RMS/H drops from **0.05788 (`Q3/e2`) → 0.04190 (`Arm 1`) → 0.03740 (`Arm 2`) → 0.03001 (`Arm 3`)** (**`-48.2%` vs `Q3/e2`**, **`-28.4%` vs `Arm 1`**, **`-19.8%` vs `Arm 2`**). Held11 Depth MAE/H drops from **0.0749 (`Q3/e2`) → 0.0379 (`Arm 3`)** (**`-49.4%`**), and Held11 IoU reaches **0.8928** (`+0.0767` vs `Q3/e2`, `+0.0069` vs `Arm 1`).
- **Structural proxy comparison:** Arm 3 recovers **17.8%** inward-facing area (GT `19.25%`) and **14.5%** multi-hit rays (GT `21.54%`) across **8 named parametric parts** (`cranial_shell`, `nape_inner_lining`, `hair_lock_01..06`) in **34.7 s pure CPU**.

## 4. Second known-geometry case — Ningguang (`10000027`) `upper_hair` (`2,396 T`, `H = 0.44800 m`, zero retuning)

Running the exact same frozen `compositional_hair.py` solver with **zero parameter changes** on Ningguang's upper hair (`hair_main + hair_bun` above `z = 1.36 m`, featuring an asymmetric side-swept fringe and a high rear bun):

| Arm (Ningguang, Zero Retuning) | Triangles (shell/nape/locks) | Val2 IoU ↑ | Val2 Hole Fill ↓ | Held11 IoU ↑ | Held11 Hole Fill ↓ | Held11 Depth MAE/H ↓ | Held8 IoU ↑ | Held8 Hole Fill ↓ | Held8 Depth MAE/H ↓ | **3D Sym RMS/H ↓** | **3D P95/H ↓** | Inward Area % | Multi-Hit Ray % | CPU Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *GT Ningguang `upper_hair`* | *2,396* | — | — | — | — | — | — | — | — | — | — | *20.02%* | *22.32%* | — |
| Arm 1 (Closed radial) | 1,260 (1260/0/0) | 0.7862 | 100.00% | 0.8205 | 95.00% | 0.0501 | 0.8296 | 99.12% | 0.0437 | 0.03310 | 0.07508 | 0.1% | 0.1% | 19.8 |
| **Arm 2 (Arch + Nape, reported selection)** | **1,268 (1116/152/0)** | **0.8196** | **14.37%** | **0.8280** | **21.83%** | **0.0421** | **0.8341** | **34.04%** | **0.0380** | **0.02590** | **0.05626** | **18.0%** | **14.5%** | **24.6** |
| Arm 3 (Comp + 3 vertical locks) | 1,270 (986/152/3) | 0.8023 | 11.30% | 0.8065 | 16.95% | 0.0522 | 0.8113 | 23.79% | 0.0480 | 0.03182 | 0.06709 | 19.1% | 14.7% | 31.3 |

**Comparison across the two cases:**
- **The open-front arch and lining reduce surface error and pooled hole filling in both cases**, cutting Ningguang's Held11 hole false-fill from **95.00% → 21.83%** (`-73.2 pp`), cutting 3D Sym RMS/H from **0.03310 → 0.02590 (`-21.8%`)**, cutting Held11 Depth MAE/H from **0.0501 → 0.0421 (`-16.0%`)**, and improving both Held11 and Held8 IoU.
- **Trade-off from adding locks:** On Ningguang, `Arm 3` further lowers hole false-fill (`16.95%` Held11, `11.30%` Val2), but vertical hanging ribbon primitives mismatch Ningguang's compact high rear bun + side-swept fringe, causing `Arm 3` to trail `Arm 2` on 3D RMS/H (`0.03182` vs `0.02590`). Val2 IoU favors Arm 3 over Arm 2 on Lumine and Arm 2 over Arm 3 on Ningguang, matching their lower 3D RMS/H. Lumine's Arm 1 has the highest Val2 IoU of all three; IoU alone therefore cannot recover the reported selection without a separate structural gate. The comparison does not establish a prospective selection rule.

The pooled hole metric weights pixels, not views. Lumine Arm 3's Held11 macro hole-fill is 28.05%, and the frontal +25° view fills 99.82% of its measured hole. Ningguang selected Arm 2's macro is 37.39%, with 99.33% frontal +25° fill. These cases retain substantial elevated-view failure. The arms share a triangle ceiling but have different control counts and optimization effort. The known-geometry aggregate includes per-view scores and a solver hash; the private fitting/evaluation runner and candidate mesh receipts are not published. The held angles also appear in previous studies. Treat the comparison as reported retrospective evidence, rather than an independently sealed new generalization test. Named parts and inward-facing/multi-hit proxies measure representation, not attachment, self-intersection, layer clearance or an artist edit response.

## 5. Historical generated-sheet comparison

These are the original archived scores. The original runner queried `final_yaw_deg` / `est_yaw_deg`, while [Q1/e4](../../Q1/e4/README.md) returns `estimated_yaw` and `estimated_dx`. This silently substituted nominal rotations and ignored offsets and the audit abstention state. The raw arm used six selected nominal panels; the clean arm used all inliers. Both were scored on the clean arm's training masks, so view selection, sample count and in-sample fit are confounded. The table is a historical silhouette fit, not measured calibration or held geometry.

| Public Real AI Sheet | Q1/e4 Detected Flips | Clean-View IoU (Raw Nominal AI) | Clean-View IoU (selected nominal) | Gain | Output Mesh | CPU Time (s) |
|---|---|---:|---:|---:|---|---:|
| `scratch/manju/.../head-with-hair/generated-eight-view.png` | `[5, 7]` | 0.9274 (min 0.8660) | **0.9477 (min 0.9282)** | **+0.0203** (`+0.0622` min) | `986 T` (`manju_editable_demo.obj`) | 19.9 |
| `references/hjt/generated/head-with-hair-eight-view-ai.png` | `[7]` | 0.8993 (min 0.8543) | **0.9035 (min 0.8575)** | **+0.0041** | `1,074 T` (2 locks) | 37.7 |

An independent ARM replay of the original runner reproduced the Manju OBJ and a similar in-sample gain (0.92726 → 0.94743), but the Lumine AI gain changed sign (0.89576 → 0.89327, one instead of two locks). These results are run-dependent. Both sheets contain complete head silhouettes rather than isolated hair masks. The Manju export is one open cranial shell (511 vertices, 986 triangles, 34 boundary edges), without lining or locks. Segmenting hair and assessing its internal gaps are prerequisites for a separate hair reconstruction test.

### Corrected prospective runner

The current demo reads the actual Q1 camera fields and honors audit abstention. It fits three arms with one solver configuration: raw nominal views, selected inlier views at nominal yaws, and the **same inlier panels** at estimated yaws and with inverse horizontal offsets. Offsets from the 96-pixel audit are scaled and rounded to integer pixels in the 128-pixel fit raster. The selection arm changes the count of training views; the camera arm isolates the handoff on that same selected roster. Panels 3 and 6 are held out of all geometry fits. All three arms are evaluated on both panels using each common gauge (nominal and audit-estimated); the full sheet participates in the camera audit, so this is a transductive, same-sheet geometry holdout rather than an independent camera test. The generated images have no verified ground-truth pose or 3D geometry. The runner records an abstention instead of fitting on unreliable camera output or insufficient clean views.



**Actual corrected regression:** The new [aggregate receipt](corrected-sheet-receipt.json) records one ARM CPU run (Python 3.14.4, NumPy 2.3.5, SciPy 1.17.0, OpenCV 4.11.0, Pillow 13.0.0). Both held panels `[3, 6]` are evaluated for every arm; neither was flagged as a conflict. All available inlier yaw estimates equal their nominal yaws in these two sheets. The last arm therefore tests horizontal offset estimates, rather than a yaw change.

| Sheet / common held gauge | Raw nominal (6 fit) | Clean nominal | Clean estimated camera (same clean fit) |
|---|---:|---:|---:|
| Manju / nominal | 0.87385 | 0.84407 (4 fit) | 0.85108 |
| Manju / estimated | 0.87157 | 0.84338 (4 fit) | 0.85149 |
| Lumine AI / nominal | 0.86554 | 0.80970 (5 fit) | 0.79917 |
| Lumine AI / estimated | 0.87569 | 0.81025 (5 fit) | 0.80156 |

Manju's offsets improve over clean nominal but remain below raw nominal; both Lumine AI gauges decline again after applying offsets. This run does not support a downstream improvement from the corrected selection-plus-camera pipeline. Its two held panels test silhouette agreement, and the generated references lack independently measured geometry. The corrected run keeps the original results intact.

![Figure 1: Original Q3/e4 recorded quantitative summary (including the historical AI comparison)](q3_e4_summary.png)

## 6. Provenance, receipts & reproduction

- Frozen solver: `researches/Q3/e4/compositional_hair.py` (SHA256 `b5bf4fa66633600e7bcae60c440584a3e3aaecab129cc24ee20b2c755e1f87f5`).
- Sealed aggregate receipt: `researches/Q3/e4/actual-summary.json` (contains aggregate metrics and per-view scalar scores only; zero copyrighted source coordinates, textures, or raw game renders).
- Historical public AI cranial-shell OBJ export: `researches/Q3/e4/manju_editable_demo.obj` (reconstructed solely from public `scratch/manju/inputs/views/head-with-hair/generated-eight-view.png`).
- Prospective public CLI (pure CPU; new output directory preserves the original artifacts):
  ```bash
  python3 researches/Q3/e4/run_ai_hair_demo.py --output-dir /tmp/q3-e4-replay
  python3 -m unittest discover -s researches/Q3/e4 -p 'test_*.py'
  ```

The original runner, JSON receipt, OBJ and figure are preserved in the Git history; the new CLI writes only a new receipt.
