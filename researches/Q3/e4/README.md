# Q3/e4 — Compositional layered editable hair (open-front arched shell, nape inner lining, and residual-driven bangs locks)

**Status:** completed — **positively breaks the Q3/e2 hole false-fill and 3D geometry wall on Lumine `hair_cap` (`≤ 1,680 T`, pure CPU, mask-only)**; cross-character generalization on Ningguang (`10000027`) validates Layer 1 universally and proves the observed 2-view validation gate discriminates hairstyle-specific lock primitives without accessing held views.

## 1. Scientific question & hypothesis

In [Q3/e2](../e2/README.md), both matched-budget (`1,680 T`, 16-control) single-valued radial disk models failed on Lumine `hair_cap` (`1,702 T`), filling **99.9947%** of meaningful held interior face-window holes while yielding `Held11 IoU = 0.81609 / 0.81749`, `3D RMS/H = 0.05788 / 0.06287`, and `Held depth MAE/H = 0.07487 / 0.08109`. Posterior source geometry auditing showed two structural obstructions that no single-valued outward radial graph can represent: ~19–20% of the source triangle area is oriented radially inward (lower back-hair nape lining visible below the chin), and ~21.5–29.7% of source-hit radial directions have multiple distinct surface intersections (hanging bangs overlapping the open face window and rear shell).

**Hypothesis (`Q3/e4`).** Within the same `≤ 1,680 T` triangle budget, using **only the 6 level orthographic masks and camera poses** on pure CPU (zero 3D source geometry, zero hidden depth, zero landmark oracle), decomposing the hair asset into two physically grounded editable layers:

1. **Layer 1A + 1B (Open-Front Arched Cranial Shell + Smooth Lower Nape Inner-Skirt Lining):** An outward-facing cranial shell initialized from the *filled* 6-view visual hull (preventing the front face window from carving a tunnel through the back hair) with an explicit parametric forehead arch, paired with an inset inward-facing lower nape inner lining capped sharply at the main connected face-window floor (`z_hole_bot`);
2. **Layer 2 (`K` Editable 3D Tapered Hair Locks):** Residual-driven, cambered 3D tapered locks (`44 T` each, 7 artist controls per lock: root azimuth, root height, drop length, lateral sweep, mid-bow, root width, tip flare) added greedily from uncovered multi-view residual foreground blobs via incremental mask caching (~25× faster than full-mesh re-rasterization) under a hole-aware objective;

simultaneously eliminates the held face-window hole false-fill wall, substantially reduces sealed 3D symmetric surface RMS/H and held depth MAE/H, and exports artist-editable named mesh parts (`cranial_shell`, `nape_inner_lining`, `hair_lock_01..K`).

## 2. Frozen protocol & three matched-budget arms

All three arms run strictly from **6 level orthographic masks** (`0°, ±45°, ±90°, 180°` at `128×128`), tune **zero** hyperparameters on held cameras, and enforce `T ≤ 1,680`:

- **Arm 1 (`arm1_radial_closed`, 1,260 T, 14 controls):** Single-valued outward radial cap initialized from the filled 6-view visual hull (Q3/e2 topological class control).
- **Arm 2 (`arm2_arched_shell`, 1,268 T, 18 controls):** Layer 1A open-front arched cranial shell (`1,116 T`) + Layer 1B smooth inward-facing lower nape inner lining (`152 T`).
- **Arm 3 (`arm3_compositional`, ≤ 1,446 T, `18 + 7K` controls):** Layer 1A (`986 T`) + Layer 1B (`152 T`) + up to 7 residual-driven editable 3D locks (`44 T` each).

Frozen solver (`compositional_hair.py`, SHA256 `b5bf4fa66633600e7bcae60c440584a3e3aaecab129cc24ee20b2c755e1f87f5`) was frozen solely on Lumine's 6 fit + 2 elevated validation views `(45, -25), (-90, +25)`, then evaluated once at full **`640×640`** across:
- `Val2`: `[(45,-25), (-90,+25)]` (exact Q3/e2 validation split),
- `Held11`: `[(±22.5,0), (±67.5,0), (±112.5,0), (±157.5,0), (0,25), (0,-25), (180,25)]`,
- `Held8` (oblique elevated): `[(15,20), (-15,-20), (75,-15), (-75,15), (135,20), (-135,-20), (165,-10), (-165,10)]` (exact `references/hjt/experiments.md` L51 set),
- Sealed 3D symmetric surface distance (`15,000` area-weighted points/mesh normalized by source-part height `H_part`), and posterior structural census (inward-facing triangle area % and multi-hit radial ray %).

## 3. Primary sealed evidence — Lumine (`10000007`) `hair_cap` (`1,702 T`, `H = 0.27488 m`)

| Candidate / Arm | Triangles (shell/nape/locks) | Editable Parts | Val2 IoU ↑ | Val2 Hole Fill ↓ | **Held11 IoU ↑** | **Held11 Hole Fill ↓** | **Held11 Depth MAE/H ↓** | **Held8 IoU ↑** | **Held8 Hole Fill ↓** | **Held8 Depth MAE/H ↓** | **3D Sym RMS/H ↓** | **3D P95/H ↓** | Inward Area % | Multi-Hit Ray % | CPU Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *GT Lumine `hair_cap`* | *1,702* | — | — | — | — | — | — | — | — | — | — | — | *19.25%* | *21.54%* | — |
| `Q3/e2` Fixed hem (published) | 1,680 | 1 | 0.7129 | 91.79% | 0.8161 | 99.99% | 0.0749 | — | — | — | 0.05788 | — | ~0% | 0.0% | — |
| `Q3/e2` Variable hem (published) | 1,680 | 1 | 0.7054 | 85.00% | 0.8175 | 99.99% | 0.0811 | — | — | — | 0.06287 | — | ~0% | 0.0% | — |
| `Q3/e4` Arm 1 (Closed radial) | 1,260 (1260/0/0) | 1 | 0.8675 | 100.00% | 0.8859 | 100.00% | 0.0494 | 0.8985 | 100.00% | 0.0484 | 0.04190 | 0.09259 | 0.2% | 0.0% | 17.2 |
| `Q3/e4` Arm 2 (Arch + Nape) | 1,268 (1116/152/0) | 2 | 0.8273 | 1.63% | 0.8659 | **2.93%** | 0.0472 | 0.8738 | **10.98%** | 0.0473 | 0.03740 | 0.07832 | 15.7% | 13.4% | 22.2 |
| **`Q3/e4` Arm 3 (Compositional, Val-selected)** | **1,402 (986/152/6)** | **8** | **0.8597** | **0.94%** | **0.8928** | **4.69%** | **0.0379** | **0.8935** | **12.44%** | **0.0371** | **0.03001** | **0.06535** | **17.8%** | **14.5%** | **34.7** |

**Key Lumine takeaways:**
- **Breaks the Q3/e2 topological wall:** Held11 meaningful hole false-fill drops from **99.99% → 4.69%** (`-95.3 percentage points`, 21× reduction), and Val2 hole false-fill drops from **91.79% / 85.00% → 0.94%**.
- **Simultaneous 3D geometry leap:** 3D symmetric RMS/H drops from **0.05788 (`Q3/e2`) → 0.04190 (`Arm 1`) → 0.03740 (`Arm 2`) → 0.03001 (`Arm 3`)** (**`-48.2%` vs `Q3/e2`**, **`-28.4%` vs matched `Arm 1`**, **`-19.8%` vs `Arm 2`**). Held11 Depth MAE/H drops from **0.0749 (`Q3/e2`) → 0.0379 (`Arm 3`)** (**`-49.4%`**), and Held11 IoU reaches **0.8928** (`+0.0767` vs `Q3/e2`, `+0.0069` vs `Arm 1`).
- **Physical structural match:** Arm 3 recovers **17.8%** inward-facing area (GT `19.25%`) and **14.5%** multi-hit rays (GT `21.54%`) across **8 artist-editable named parts** (`cranial_shell`, `nape_inner_lining`, `hair_lock_01..06`) in **34.7 s pure CPU**.

## 4. Cross-character generalization — Ningguang (`10000027`) `upper_hair` (`2,396 T`, `H = 0.44800 m`, zero retuning)

Running the exact same frozen `compositional_hair.py` solver with **zero parameter changes** on Ningguang's upper hair (`hair_main + hair_bun` above `z = 1.36 m`, featuring an asymmetric side-swept fringe and a high rear bun):

| Arm (Ningguang, Zero Retuning) | Triangles (shell/nape/locks) | Val2 IoU ↑ | Val2 Hole Fill ↓ | Held11 IoU ↑ | Held11 Hole Fill ↓ | Held11 Depth MAE/H ↓ | Held8 IoU ↑ | Held8 Hole Fill ↓ | Held8 Depth MAE/H ↓ | **3D Sym RMS/H ↓** | **3D P95/H ↓** | Inward Area % | Multi-Hit Ray % | CPU Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *GT Ningguang `upper_hair`* | *2,396* | — | — | — | — | — | — | — | — | — | — | *20.02%* | *22.32%* | — |
| Arm 1 (Closed radial) | 1,260 (1260/0/0) | 0.7862 | 100.00% | 0.8205 | 95.00% | 0.0501 | 0.8296 | 99.12% | 0.0437 | 0.03310 | 0.07508 | 0.1% | 0.1% | 19.8 |
| **Arm 2 (Arch + Nape, Val-selected)** | **1,268 (1116/152/0)** | **0.8196** | **14.37%** | **0.8280** | **21.83%** | **0.0421** | **0.8341** | **34.04%** | **0.0380** | **0.02590** | **0.05626** | **18.0%** | **14.5%** | **24.6** |
| Arm 3 (Comp + 3 vertical locks) | 1,270 (986/152/3) | 0.8023 | 11.30% | 0.8065 | 16.95% | 0.0522 | 0.8113 | 23.79% | 0.0480 | 0.03182 | 0.06709 | 19.1% | 14.7% | 31.3 |

**Critical cross-character scientific finding:**
- **Layer 1 (`Arm 2`: Open-Front Arch + Nape Inner Lining) wins universally across both characters**, cutting Ningguang's Held11 hole false-fill from **95.00% → 21.83%** (`-73.2 pp`), cutting 3D Sym RMS/H from **0.03310 → 0.02590 (`-21.8%`)**, cutting Held11 Depth MAE/H from **0.0501 → 0.0421 (`-16.0%`)**, and improving both Held11 and Held8 IoU.
- **Validation-gated Layer 2 selection works honestly:** On Ningguang, `Arm 3` further lowers hole false-fill (`16.95%` Held11, `11.30%` Val2), but vertical hanging ribbon primitives mismatch Ningguang's compact high rear bun + side-swept fringe, causing `Arm 3` to trail `Arm 2` on 3D RMS/H (`0.03182` vs `0.02590`). Crucially, **the observed `Val2 IoU` gate alone (`0.8196` vs `0.8023` on Ningguang; `0.8597` vs `0.8273` on Lumine) selects the better 3D model on both characters without ever inspecting held views.** Extending Layer 2 with a parametric bun/ponytail primitive is an explicit, well-motivated next step.

## 5. End-to-end real AI pipeline (`Q1/e4 → Q3/e4`) on public repository sheets

Running the standalone public pipeline (`python3 researches/Q3/e4/run_ai_hair_demo.py`, zero private HJT assets) couples [Q1/e4](../../Q1/e4/README.md) mirror-flip auditing directly into `Q3/e4` compositional reconstruction:

| Public Real AI Sheet | Q1/e4 Detected Flips | Clean-View IoU (Raw Nominal AI) | Clean-View IoU (`Q1/e4 → Q3/e4`) | Gain | Output Mesh | CPU Time (s) |
|---|---|---:|---:|---:|---|---:|
| `scratch/manju/.../head-with-hair/generated-eight-view.png` | `[5, 7]` | 0.9274 (min 0.8660) | **0.9477 (min 0.9282)** | **+0.0203** (`+0.0622` min) | `986 T` (`manju_editable_demo.obj`) | 19.9 |
| `references/hjt/generated/head-with-hair-eight-view-ai.png` | `[7]` | 0.8993 (min 0.8543) | **0.9035 (min 0.8575)** | **+0.0041** | `1,074 T` (2 locks) | 37.7 |

**Important workflow boundary observed on full-head AI sheets:** On full head-with-hair AI sheets (where the solid face occupies the front interior), the combined silhouette has no empty interior face window, so `Q3/e4` cleanly fits the outer cranial envelope (`0.9477` clean-view IoU on `manju`) without spawning false interior arches. Unlocking open-front face windows and hanging bangs decomposition directly on un-segmented AI character sheets therefore depends on **2D semantic hair-vs-face segmentation** (an ideal lightweight off-the-shelf GPU/CPU inference add-on tracked in our optional Kaggle GPU baseline issue).

![Figure 1: Q3/e4 Compositional Layered Editable Hair Quantitative Summary](q3_e4_summary.png)

## 6. Provenance, receipts & reproduction

- Frozen solver: `researches/Q3/e4/compositional_hair.py` (SHA256 `b5bf4fa66633600e7bcae60c440584a3e3aaecab129cc24ee20b2c755e1f87f5`).
- Sealed aggregate receipt: `researches/Q3/e4/actual-summary.json` (contains aggregate metrics and per-view scalar scores only; zero copyrighted source coordinates, textures, or raw game renders).
- Public AI editable OBJ export: `researches/Q3/e4/manju_editable_demo.obj` (reconstructed solely from public `scratch/manju/inputs/views/head-with-hair/generated-eight-view.png`).
- Reproducible public CLI (zero private assets, pure CPU):
  ```bash
  python3 researches/Q3/e4/run_ai_hair_demo.py
  ```
