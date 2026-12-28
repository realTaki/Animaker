#!/usr/bin/env python3
"""Deterministic 3D clay comparison & error-diagnostic figure generator for Q3/e5.

Generates the known-geometry 3D model-vs-generated clay figures and diagnostic maps directly
from a replayed mesh cache (`meshes_cache.pkl` produced by `run_known_geometry_eval.py --save-meshes`)
and verified scalar receipts (`actual-summary.json`).

Uses untextured studio-clay shading only (no third-party game textures) with semantic part colors:
  - Neutral warm clay : Ground-truth reference hair mesh (external private FBX subset)
  - Steel blue        : Layer 1A open-front cranial shell
  - Deep teal         : Layer 1B smooth lower nape inner lining
  - Warm terracotta   : Layer 2 sculpted volumetric hair masses / buns (80 T)
  - Golden amber      : Layer 2 tapered hanging hair locks (44 T)
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from scipy.ndimage import binary_fill_holes

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from compositional_hair import camera_basis, rasterize_mask_fast

PART_COLORS = {
    "gt": np.array([0.82, 0.78, 0.73], dtype=np.float32),
    "shell": np.array([0.36, 0.54, 0.72], dtype=np.float32),
    "nape": np.array([0.15, 0.48, 0.52], dtype=np.float32),
    "mass": np.array([0.85, 0.42, 0.26], dtype=np.float32),
    "lock": np.array([0.89, 0.67, 0.19], dtype=np.float32),
    "closed": np.array([0.58, 0.64, 0.72], dtype=np.float32),
}


def compute_flat_normals(tris_xyz: np.ndarray) -> np.ndarray:
    e1 = tris_xyz[:, 1] - tris_xyz[:, 0]
    e2 = tris_xyz[:, 2] - tris_xyz[:, 0]
    n = np.cross(e1, e2)
    lens = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.maximum(lens, 1e-12)


def render_clay_parts(
    parts_list: list[tuple[np.ndarray, np.ndarray]],
    target: np.ndarray,
    scale: float,
    yaw_deg: float,
    elev_deg: float = 0.0,
    size: int = 320,
    bg=(0.975, 0.978, 0.985),
    backface_cull: bool = True,
) -> np.ndarray:
    """Orthographic studio-lit clay software rasterizer (pure NumPy, deterministic)."""
    right, up, near = camera_basis(yaw_deg, elev_deg)
    R = np.vstack([right, up, near])
    key_cam = np.array([-0.38, 0.62, 0.68], dtype=np.float64)
    key_cam /= np.linalg.norm(key_cam)
    fill_cam = np.array([0.55, 0.22, 0.80], dtype=np.float64)
    fill_cam /= np.linalg.norm(fill_cam)
    rim_cam = np.array([0.0, 0.82, -0.57], dtype=np.float64)
    rim_cam /= np.linalg.norm(rim_cam)

    l_key = R.T @ key_cam
    l_fill = R.T @ fill_cam
    l_rim = R.T @ rim_cam

    img = np.empty((size, size, 3), dtype=np.float32)
    img[:, :] = bg
    zbuf = np.full((size, size), -np.inf, dtype=np.float64)

    for tris_xyz, base_rgb in parts_list:
        if tris_xyz is None or len(tris_xyz) == 0:
            continue
        nrm = compute_flat_normals(tris_xyz)
        P = tris_xyz - target[None, None, :]
        X = size * 0.5 + scale * (P @ right)
        Y = size * 0.5 - scale * (P @ up)
        Z = P @ near

        area2 = (X[:, 1] - X[:, 0]) * (Y[:, 2] - Y[:, 0]) - (Y[:, 1] - Y[:, 0]) * (X[:, 2] - X[:, 0])
        if backface_cull:
            valid = np.nonzero(area2 < -1e-9)[0]
        else:
            valid = np.nonzero(np.abs(area2) > 1e-9)[0]

        ndotk = np.clip(nrm @ l_key, 0.0, 1.0)
        ndotf = np.clip(nrm @ l_fill, 0.0, 1.0)
        ndotr = np.clip(nrm @ l_rim, 0.0, 1.0)
        ndotv = np.clip(np.abs(nrm @ near), 0.0, 1.0)
        fresnel = (1.0 - ndotv) ** 2.2
        shade = np.clip(0.30 + 0.56 * ndotk + 0.20 * ndotf + 0.18 * ndotr * fresnel, 0.22, 1.12)

        for ti in valid:
            x0, x1, x2 = X[ti]
            y0, y1, y2 = Y[ti]
            minx = max(0, int(np.floor(min(x0, x1, x2))))
            maxx = min(size - 1, int(np.ceil(max(x0, x1, x2))))
            miny = max(0, int(np.floor(min(y0, y1, y2))))
            maxy = min(size - 1, int(np.ceil(max(y0, y1, y2))))
            if minx > maxx or miny > maxy:
                continue
            xs = np.arange(minx, maxx + 1, dtype=np.float64) + 0.5
            ys = np.arange(miny, maxy + 1, dtype=np.float64) + 0.5
            px, py = np.meshgrid(xs, ys)
            denom = area2[ti]
            w0 = ((x1 - px) * (y2 - py) - (y1 - py) * (x2 - px)) / denom
            w1 = ((x2 - px) * (y0 - py) - (y2 - py) * (x0 - px)) / denom
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
            if not np.any(inside):
                continue
            z = w0 * Z[ti, 0] + w1 * Z[ti, 1] + w2 * Z[ti, 2]
            sub_z = zbuf[miny:maxy + 1, minx:maxx + 1]
            upd = inside & (z > sub_z)
            if not np.any(upd):
                continue
            sub_z[upd] = z[upd]
            col = np.clip(base_rgb * float(shade[ti]), 0.0, 1.0)
            img[miny:maxy + 1, minx:maxx + 1][upd] = col
    return img


def arm_parts_for_render(arm_key: str, arm_mesh: dict) -> list[tuple[np.ndarray, np.ndarray]]:
    pt = arm_mesh["parts_tris"]
    if arm_key == "arm1_radial_closed":
        return [(pt["cranial_shell"], PART_COLORS["closed"])]
    out = [(pt["cranial_shell"], PART_COLORS["shell"])]
    if len(pt.get("nape_inner_lining", [])) > 0:
        out.append((pt["nape_inner_lining"], PART_COLORS["nape"]))
    for m in pt.get("masses", []):
        out.append((m, PART_COLORS["mass"]))
    for l in pt.get("locks", []):
        out.append((l, PART_COLORS["lock"]))
    return out


def render_lumine_figure(cache: dict, summary: dict, out_path: Path, size: int = 280) -> None:
    views = [(0.0, 0.0, "Front 0°"), (35.0, 12.0, "3/4 Oblique"), (180.0, 10.0, "Back 180°")]
    rows_spec = [
        ("lumine_hair_cap", "GT", "Lumine hair_cap\nGT (1,702 T)"),
        ("lumine_hair_cap", "arm1_radial_closed", "hair_cap\nArm 1 Closed"),
        ("lumine_hair_cap", "arm3_ribbon_only", "hair_cap\nArm 3 +Locks"),
        ("lumine_hair_cap", "arm4_multi_primitive", "hair_cap\nArm 4 Multi-Prim"),
        ("lumine_full_hair", "GT", "Lumine full_hair\nGT (2,073 T)"),
        ("lumine_full_hair", "arm3_ribbon_only", "full_hair\nArm 3 +Locks"),
        ("lumine_full_hair", "arm4_multi_primitive", "full_hair\nArm 4 Multi-Prim"),
    ]
    fig, axs = plt.subplots(len(rows_spec), len(views), figsize=(9.2, 16.0), layout="constrained")
    for r, (ckey, akey, ylabel) in enumerate(rows_spec):
        cd = cache["chars"][ckey]
        scale = (size * 0.80) / cd["span"]
        for c, (yaw, elev, vtitle) in enumerate(views):
            ax = axs[r, c]
            if akey == "GT":
                img = render_clay_parts([(cd["gt_tris"], PART_COLORS["gt"])], cd["target"], scale, yaw, elev, size=size)
            else:
                img = render_clay_parts(arm_parts_for_render(akey, cd["arms"][akey]), cd["target"], scale, yaw, elev, size=size)
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#CBD5E1")
                sp.set_linewidth(0.7)
            if r == 0:
                ax.set_title(vtitle, fontsize=10.5, fontweight="bold")
            if c == 0:
                ax.set_ylabel(ylabel, fontsize=8.8, fontweight="bold")
            if c == len(views) - 1 and akey != "GT":
                arm_m = summary[ckey]["arms"][akey]
                ax.set_xlabel(
                    f"Held11 IoU {arm_m['held11_640']['iou_mean']:.4f} | HF {arm_m['held11_640']['hole_fill_pooled']*100:.1f}% | RMS/H {arm_m['surface_3d']['sym_rms_over_H']:.4f}",
                    fontsize=7.6,
                )
    handles = [
        Patch(facecolor=PART_COLORS["gt"], label="Ground Truth (clay)"),
        Patch(facecolor=PART_COLORS["closed"], label="Arm 1 Closed Shell"),
        Patch(facecolor=PART_COLORS["shell"], label="Layer 1A Cranial Shell"),
        Patch(facecolor=PART_COLORS["nape"], label="Layer 1B Nape Lining"),
        Patch(facecolor=PART_COLORS["mass"], label="Layer 2 Volumetric Mass (80 T)"),
        Patch(facecolor=PART_COLORS["lock"], label="Layer 2 Tapered Lock (44 T)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8.8)
    fig.suptitle("Lumine (10000007): Model Hair vs. Nested Arms (3D Clay)", fontsize=12, fontweight="bold")
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def render_ningguang_figure(cache: dict, summary: dict, out_path: Path, size: int = 280) -> None:
    cd = cache["chars"]["ningguang_upper_hair"]
    scale = (size * 0.80) / cd["span"]
    views = [(0.0, 0.0, "Front 0°"), (45.0, 12.0, "Oblique 45°"), (90.0, 8.0, "Side 90°"), (180.0, 10.0, "Back 180°")]
    rows_spec = [
        ("GT", "GT upper_hair\n(2,396 T)"),
        ("arm1_radial_closed", "Arm 1 Closed\n(1,260 T)"),
        ("arm2_arched_shell", "Arm 2 Shell\n(1,138 T)"),
        ("arm3_ribbon_only", "Arm 3 +Locks\n(1,402 T)"),
        ("arm4_multi_primitive", "Arm 4 Multi-Prim\n(1,634 T)"),
    ]
    fig, axs = plt.subplots(len(rows_spec), len(views), figsize=(11.2, 12.6), layout="constrained")
    z_crown = cd["arms"]["arm4_multi_primitive"]["z_crown_top"]
    y_crown = size * 0.5 - scale * (z_crown - cd["target"][2])
    for r, (akey, ylabel) in enumerate(rows_spec):
        for c, (yaw, elev, vtitle) in enumerate(views):
            ax = axs[r, c]
            if akey == "GT":
                img = render_clay_parts([(cd["gt_tris"], PART_COLORS["gt"])], cd["target"], scale, yaw, elev, size=size)
            else:
                img = render_clay_parts(arm_parts_for_render(akey, cd["arms"][akey]), cd["target"], scale, yaw, elev, size=size)
            ax.imshow(img)
            if elev == 0.0 and akey in ("GT", "arm4_multi_primitive"):
                ax.axhline(y_crown, color="#2563EB", linestyle="--", linewidth=1.1, alpha=0.85)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#CBD5E1")
                sp.set_linewidth(0.7)
            if r == 0:
                ax.set_title(vtitle, fontsize=10.5, fontweight="bold")
            if c == 0:
                ax.set_ylabel(ylabel, fontsize=9.0, fontweight="bold")
            if c == len(views) - 1 and akey != "GT":
                arm_m = summary["ningguang_upper_hair"]["arms"][akey]
                ax.set_xlabel(
                    f"Held11 {arm_m['held11_640']['iou_mean']:.4f} | HF {arm_m['held11_640']['hole_fill_pooled']*100:.1f}% | RMS/H {arm_m['surface_3d']['sym_rms_over_H']:.4f}",
                    fontsize=7.6,
                )
    fig.suptitle("Ningguang (10000027) upper_hair: High-Bun 3D Comparison", fontsize=12, fontweight="bold")
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def render_error_diagnostics(cache: dict, out_path: Path, size: int = 256) -> None:
    specs = [
        ("lumine_hair_cap", "Lumine hair_cap"),
        ("lumine_full_hair", "Lumine full_hair"),
        ("ningguang_upper_hair", "Ningguang upper_hair"),
    ]
    cols = [
        ("arm1_radial_closed", 0.0, 0.0, "Arm 1 Front 0°"),
        ("arm3_ribbon_only", 22.5, 0.0, "Arm 3 Held 22.5°"),
        ("arm4_multi_primitive", 22.5, 0.0, "Arm 4 Held 22.5°"),
        ("arm4_multi_primitive", 0.0, 25.0, "Arm 4 Elevated (0°,+25°)"),
    ]
    palette = np.array([
        [244, 246, 250],  # background
        [98, 134, 179],   # TP
        [235, 134, 52],   # FP outside hole
        [34, 163, 171],   # FN
        [220, 38, 127],   # Hole false fill
        [214, 238, 220],  # Hole preserved open
    ], dtype=np.uint8)

    fig, axs = plt.subplots(len(specs), len(cols), figsize=(11.6, 8.6), layout="constrained")
    for r, (ckey, clabel) in enumerate(specs):
        cd = cache["chars"][ckey]
        scale = (size * 0.80) / cd["span"]
        for c, (akey, yaw, elev, title) in enumerate(cols):
            ax = axs[r, c]
            m_gt = rasterize_mask_fast(cd["gt_tris"], cd["target"], scale, yaw, elev, size=size, backface_cull=True)
            m_pr = rasterize_mask_fast(cd["arms"][akey]["tris_xyz"], cd["target"], scale, yaw, elev, size=size, backface_cull=True)
            h_gt = binary_fill_holes(m_gt) & (~m_gt)
            cls = np.zeros((size, size), dtype=np.uint8)
            cls[m_gt & m_pr] = 1
            cls[(~m_gt) & (~h_gt) & m_pr] = 2
            cls[m_gt & (~m_pr)] = 3
            cls[h_gt & m_pr] = 4
            cls[h_gt & (~m_pr)] = 5
            ax.imshow(palette[cls], interpolation="nearest")
            hc = int(np.count_nonzero(h_gt))
            hf = int(np.count_nonzero(h_gt & m_pr))
            u = int(np.count_nonzero(m_gt | m_pr))
            iou = np.count_nonzero(m_gt & m_pr) / max(1, u)
            hf_str = f"HF {100.0*hf/hc:.1f}%" if hc >= 20 else "HF n/a"
            ax.set_xlabel(f"IoU {iou:.3f} | {hf_str}", fontsize=8.2)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(title, fontsize=9.8, fontweight="bold")
            if c == 0:
                ax.set_ylabel(clabel, fontsize=9.2, fontweight="bold")
            if c == 3:
                for sp in ax.spines.values():
                    sp.set_color("#DC2626")
                    sp.set_linewidth(1.8)
    handles = [
        Patch(facecolor=palette[1] / 255.0, label="True Positive"),
        Patch(facecolor=palette[2] / 255.0, label="False Positive"),
        Patch(facecolor=palette[3] / 255.0, label="False Negative"),
        Patch(facecolor=palette[4] / 255.0, label="Hole False-Fill"),
        Patch(facecolor=palette[5] / 255.0, label="Open Hole Preserved"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=8.5)
    fig.suptitle("Silhouette, Hole-Fill & Elevated (0°,+25°) Failure Diagnostics", fontsize=12, fontweight="bold")
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh-cache", required=True, type=Path, help="meshes_cache.pkl from run_known_geometry_eval.py --save-meshes")
    parser.add_argument("--summary-json", type=Path, default=HERE / "actual-summary.json")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    with args.mesh_cache.open("rb") as f:
        cache = pickle.load(f)
    summary = json.loads(args.summary_json.read_text())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    render_lumine_figure(cache, summary, args.output_dir / "lumine_hair_3d_comparison.png")
    render_ningguang_figure(cache, summary, args.output_dir / "ningguang_hair_3d_comparison.png")
    render_error_diagnostics(cache, args.output_dir / "error_and_hole_diagnostics.png")
    print(f"Rendered known-geometry diagnostic figures to {args.output_dir}")


if __name__ == "__main__":
    main()
