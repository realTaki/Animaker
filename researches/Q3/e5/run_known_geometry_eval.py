#!/usr/bin/env python3
"""Executable known-geometry driver for Q3/e5 (original 640px + 3D surface evaluation pipeline).

Replays the exact 3-subset × 4-arm known-geometry benchmark from external private HJT FBX files:
  - Lumine (10000007) hair_cap (1,702 T)
  - Lumine (10000007) full_hair (2,073 T: hair_cap + side_lock_1 + side_lock_2)
  - Ningguang (10000027) upper_hair (2,396 T: hair_main[centroid z >= 1.36 m] + hair_bun)

No private third-party geometry or textures are distributed in this repository. External asset identities
are checked against `external-input-identities.json` before running, and outputs can be verified directly
against the frozen `actual-summary.json` via `--verify-against`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_fill_holes

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from compositional_hair import fit_hair_arm_v3, rasterize_mask_fast
from hjt_eval_kit import (
    load_lumine_subsets,
    load_ningguang_subsets,
    sample_surface_points,
    symmetric_surface_metrics,
)
from verify_replay import sha256_file, verify_known_geometry_replay

FIT_YAWS = [0.0, 45.0, 90.0, -45.0, -90.0, 180.0]
VAL_CAMS = [(45.0, -25.0), (-90.0, 25.0)]
HELD11_CAMS = [
    (22.5, 0.0), (-22.5, 0.0), (67.5, 0.0), (-67.5, 0.0),
    (112.5, 0.0), (-112.5, 0.0), (157.5, 0.0), (-157.5, 0.0),
    (0.0, 25.0), (0.0, -25.0), (180.0, 25.0),
]
HELD8_CAMS = [
    (15.0, 20.0), (-15.0, -20.0), (75.0, -15.0), (-75.0, 15.0),
    (135.0, 20.0), (-135.0, -20.0), (165.0, -10.0), (-165.0, 10.0),
]
ARMS = ["arm1_radial_closed", "arm2_arched_shell", "arm3_ribbon_only", "arm4_multi_primitive"]
SURFACE_SAMPLES = 15000
SURFACE_SEED = 42


def eval_camera_split(gt_tris, pred_tris, target, scale, cams, H_norm, size=640):
    per_view = []
    tot_hole_px = 0
    tot_hole_fill_px = 0
    view_hfs = []
    ious = []
    depth_maes = []
    h_thresh = 200 if size >= 512 else 20
    for yaw, elev in cams:
        m_gt, d_gt = rasterize_mask_fast(gt_tris, target, scale, yaw, elev, size=size, backface_cull=True, return_depth=True)
        m_pr, d_pr = rasterize_mask_fast(pred_tris, target, scale, yaw, elev, size=size, backface_cull=True, return_depth=True)
        inter = int(np.count_nonzero(m_gt & m_pr))
        union = int(np.count_nonzero(m_gt | m_pr))
        iou = inter / union if union > 0 else 0.0
        ious.append(iou)

        h_gt = binary_fill_holes(m_gt) & (~m_gt)
        hc = int(np.count_nonzero(h_gt))
        hf_px = int(np.count_nonzero(h_gt & m_pr))
        hf_rate = (hf_px / hc) if hc >= h_thresh else None
        if hc >= h_thresh:
            tot_hole_px += hc
            tot_hole_fill_px += hf_px
            view_hfs.append(hf_rate)

        shared = m_gt & m_pr
        if np.any(shared):
            d_mae = float(np.mean(np.abs(d_gt[shared] - d_pr[shared])) / H_norm)
            depth_maes.append(d_mae)
        else:
            d_mae = None

        per_view.append({
            "yaw": yaw,
            "elev": elev,
            "iou": round(iou, 5),
            "hole_px": hc,
            "hole_fill_px": hf_px,
            "hole_fill_rate": round(hf_rate, 5) if hf_rate is not None else None,
            "depth_mae_over_H": round(d_mae, 5) if d_mae is not None else None,
        })

    return {
        "n_views": len(cams),
        "iou_mean": round(float(np.mean(ious)), 5),
        "iou_min": round(float(np.min(ious)), 5),
        "hole_views": len(view_hfs),
        "hole_total_px": tot_hole_px,
        "hole_fill_px": tot_hole_fill_px,
        "hole_fill_pooled": round(tot_hole_fill_px / tot_hole_px, 5) if tot_hole_px > 0 else 0.0,
        "hole_fill_view_mean": round(float(np.mean(view_hfs)), 5) if view_hfs else 0.0,
        "depth_mae_over_H_mean": round(float(np.mean(depth_maes)), 5) if depth_maes else None,
        "per_view": per_view,
    }


def structural_census(tris_xyz, center):
    e1 = tris_xyz[:, 1] - tris_xyz[:, 0]
    e2 = tris_xyz[:, 2] - tris_xyz[:, 0]
    nrm = np.cross(e1, e2)
    areas = 0.5 * np.linalg.norm(nrm, axis=1)
    cent = tris_xyz.mean(axis=1)
    rad = cent - center[None, :]
    inward = (np.sum(nrm * rad, axis=1) < 0.0)
    inward_area_frac = float(areas[inward].sum() / max(1e-12, areas.sum()))

    thetas = np.linspace(math.radians(15), math.radians(165), 30)
    phis = np.linspace(-math.pi, math.pi, 48, endpoint=False)
    dirs = np.array([[math.sin(th) * math.sin(ph), -math.sin(th) * math.cos(ph), math.cos(th)]
                     for th in thetas for ph in phis], dtype=np.float64)
    v0 = tris_xyz[:, 0]
    s_vec = center[None, :] - v0
    hit_rays = 0
    multi_hit_rays = 0
    for d in dirs:
        h = np.cross(d[None, :], e2)
        a = np.sum(e1 * h, axis=1)
        ok = np.abs(a) > 1e-10
        f = np.zeros_like(a)
        f[ok] = 1.0 / a[ok]
        u = f * np.sum(s_vec * h, axis=1)
        ok &= (u >= 0.0) & (u <= 1.0)
        if not np.any(ok):
            continue
        q = np.cross(s_vec[ok], e1[ok])
        v = f[ok] * np.sum(d[None, :] * q, axis=1)
        t = f[ok] * np.sum(e2[ok] * q, axis=1)
        hits = t[(v >= 0.0) & (u[ok] + v <= 1.0) & (t > 1e-5)]
        if len(hits) > 0:
            hit_rays += 1
            if len(hits) >= 2 and (hits.max() - hits.min()) > 0.005:
                multi_hit_rays += 1
    return {
        "n_tris": int(len(tris_xyz)),
        "inward_area_frac": round(inward_area_frac, 4),
        "hit_rays": hit_rays,
        "multi_hit_rays": multi_hit_rays,
        "multi_hit_frac": round(multi_hit_rays / max(1, hit_rays), 4),
    }


def eval_character(name, gt_tris, *, collect_meshes=False):
    pts = gt_tris.reshape(-1, 3)
    bmin, bmax = pts.min(0), pts.max(0)
    target = 0.5 * (bmin + bmax)
    H_part = float(bmax[2] - bmin[2])
    span = float(np.max(bmax - bmin))
    scale128 = (128 * 0.80) / span
    scale640 = (640 * 0.80) / span

    fit_masks_128 = [rasterize_mask_fast(gt_tris, target, scale128, y, 0.0, size=128, backface_cull=True) for y in FIT_YAWS]
    gt_pts_3d = sample_surface_points(gt_tris, n_samples=SURFACE_SAMPLES, seed=SURFACE_SEED)
    gt_cen = structural_census(gt_tris, target)

    out = {
        "character": name,
        "gt_tris": int(len(gt_tris)),
        "H_part_m": round(H_part, 5),
        "gt_census": gt_cen,
        "arms": {},
    }
    mesh_entry = None
    if collect_meshes:
        mesh_entry = {
            "gt_tris": gt_tris,
            "target": target,
            "H_part": H_part,
            "span": span,
            "scale128": scale128,
            "scale640": scale640,
            "arms": {},
        }

    print(f"\n================ {name} ({len(gt_tris)} T, H={H_part:.5f} m) ================", flush=True)
    for arm in ARMS:
        res = fit_hair_arm_v3(fit_masks_128, FIT_YAWS, target, scale128, size=128, arm=arm)
        pred_tris = res["tris_xyz"]
        fit6_640 = eval_camera_split(gt_tris, pred_tris, target, scale640, [(y, 0.0) for y in FIT_YAWS], H_part, size=640)
        val2_640 = eval_camera_split(gt_tris, pred_tris, target, scale640, VAL_CAMS, H_part, size=640)
        held11_640 = eval_camera_split(gt_tris, pred_tris, target, scale640, HELD11_CAMS, H_part, size=640)
        held8_640 = eval_camera_split(gt_tris, pred_tris, target, scale640, HELD8_CAMS, H_part, size=640)

        pr_pts_3d = sample_surface_points(pred_tris, n_samples=SURFACE_SAMPLES, seed=SURFACE_SEED)
        s3d_raw = symmetric_surface_metrics(gt_pts_3d, pr_pts_3d, H_part)
        s3d = {
            "sym_rms_over_H": round(float(s3d_raw.get("sym_rms_over_H", 0.0)), 5),
            "sym_p95_over_H": round(float(s3d_raw.get("sym_p95_over_H", 0.0)), 5),
            "gt_to_pred_rms_over_H": round(float(s3d_raw.get("gt_to_pred_rms_over_H", s3d_raw.get("a_to_b_rms_over_H", 0.0))), 5),
            "pred_to_gt_rms_over_H": round(float(s3d_raw.get("pred_to_gt_rms_over_H", s3d_raw.get("b_to_a_rms_over_H", 0.0))), 5),
            "raw_keys": {k: round(float(v), 5) for k, v in s3d_raw.items() if isinstance(v, (int, float))},
        }
        cen = structural_census(pred_tris, target)
        named_parts = 1 + (1 if res["nape_tris"] > 0 else 0) + res["n_active_masses"] + res["n_active_locks"]

        out["arms"][arm] = {
            "arm": arm,
            "n_tris": res["n_tris"],
            "shell_tris": res["shell_tris"],
            "nape_tris": res["nape_tris"],
            "n_active_masses": res["n_active_masses"],
            "n_active_locks": res["n_active_locks"],
            "n_controls": res["n_controls"],
            "named_editable_parts": named_parts,
            "crown_separated_top": res["crown_separated_top"],
            "runtime_sec": res["runtime_sec"],
            "eval_calls": res["eval_calls"],
            "fit6_640": fit6_640,
            "val2_640": val2_640,
            "held11_640": held11_640,
            "held8_640": held8_640,
            "surface_3d": s3d,
            "census": cen,
        }
        if collect_meshes:
            mesh_entry["arms"][arm] = {
                "tris_xyz": res["tris_xyz"],
                "parts_tris": res["parts_tris"],
                "n_tris": res["n_tris"],
                "n_active_masses": res["n_active_masses"],
                "n_active_locks": res["n_active_locks"],
                "crown_separated_top": res["crown_separated_top"],
                "z_crown_top": float(res["env"]["z_crown_top"]),
                "z_top": float(res["env"]["z_top"]),
                "runtime_sec": res["runtime_sec"],
            }
        print(
            f"  {arm:21s} | T={res['n_tris']:4d} (m={res['n_active_masses']},l={res['n_active_locks']}) "
            f"| Val2={val2_640['iou_mean']:.4f} (HF={val2_640['hole_fill_pooled']:.3f}) "
            f"| Held11={held11_640['iou_mean']:.4f} (HF={held11_640['hole_fill_pooled']:.3f}) "
            f"| Held8={held8_640['iou_mean']:.4f} | 3D RMS/H={s3d['sym_rms_over_H']:.5f} | {res['runtime_sec']:.1f}s",
            flush=True,
        )
    return out, mesh_entry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lumine-fbx", required=True, type=Path, help="Local path to external Lumine FBX")
    parser.add_argument("--ningguang-fbx", required=True, type=Path, help="Local path to external Ningguang FBX")
    parser.add_argument("--output-dir", required=True, type=Path, help="Output directory for replay receipt and optional meshes")
    parser.add_argument("--verify-against", type=Path, default=HERE / "actual-summary.json",
                        help="Frozen summary JSON to verify against (pass '' to skip verification)")
    parser.add_argument("--save-meshes", action="store_true", help="Save fitted meshes to output-dir/meshes_cache.pkl for render_figures.py")
    parser.add_argument("--allow-unverified-inputs", action="store_true",
                        help="Allow FBX files whose SHA256 differs from external-input-identities.json")
    args = parser.parse_args()

    identities = json.loads((HERE / "external-input-identities.json").read_text())
    solver_sha = sha256_file(HERE / "compositional_hair.py")
    expected_solver_sha = identities["pinned_code"]["compositional_hair.py"]
    if solver_sha != expected_solver_sha:
        raise RuntimeError(f"Frozen solver SHA mismatch: {solver_sha} != {expected_solver_sha}")

    lum_sha = sha256_file(args.lumine_fbx)
    nin_sha = sha256_file(args.ningguang_fbx)
    exp_lum = identities["private_external_assets"]["lumine_10000007"]["sha256"]
    exp_nin = identities["private_external_assets"]["ningguang_10000027"]["sha256"]
    if not args.allow_unverified_inputs:
        if lum_sha != exp_lum:
            raise RuntimeError(f"Lumine FBX SHA mismatch: {lum_sha} != {exp_lum}")
        if nin_sha != exp_nin:
            raise RuntimeError(f"Ningguang FBX SHA mismatch: {nin_sha} != {exp_nin}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    lum = load_lumine_subsets(str(args.lumine_fbx))
    nin = load_ningguang_subsets(str(args.ningguang_fbx))

    lum_cap = lum["parts"]["hair_cap"][0]
    lum_full = np.concatenate([lum["parts"]["hair_cap"][0], lum["parts"]["side_lock_1"][0], lum["parts"]["side_lock_2"][0]], axis=0)
    hm_tr = nin["parts"]["hair_main"][0]
    nin_upper = np.concatenate([hm_tr[hm_tr[:, :, 2].mean(axis=1) >= 1.36], nin["parts"]["hair_bun"][0]], axis=0)

    res_lum_cap, m_lum_cap = eval_character("Lumine_10000007_hair_cap", lum_cap, collect_meshes=args.save_meshes)
    res_lum_full, m_lum_full = eval_character("Lumine_10000007_full_hair", lum_full, collect_meshes=args.save_meshes)
    res_nin_upper, m_nin_upper = eval_character("Ningguang_10000027_upper_hair", nin_upper, collect_meshes=args.save_meshes)

    receipt = {
        "experiment": "Q3/e5",
        "solver_version": "compositional_hair_v3.1_frozen",
        "solver_sha256": solver_sha,
        "driver_sha256": sha256_file(Path(__file__)),
        "eval_kit_sha256": sha256_file(HERE / "hjt_eval_kit.py"),
        "external_inputs_verified": {
            "lumine_fbx_sha256": lum_sha,
            "lumine_fbx_bytes": args.lumine_fbx.stat().st_size,
            "ningguang_fbx_sha256": nin_sha,
            "ningguang_fbx_bytes": args.ningguang_fbx.stat().st_size,
        },
        "total_wall_sec": round(time.perf_counter() - t_all, 2),
        "cameras": {
            "fit6_yaws": FIT_YAWS,
            "val2": [list(c) for c in VAL_CAMS],
            "held11": [list(c) for c in HELD11_CAMS],
            "held8": [list(c) for c in HELD8_CAMS],
        },
        "lumine_hair_cap": res_lum_cap,
        "lumine_full_hair": res_lum_full,
        "ningguang_upper_hair": res_nin_upper,
    }
    out_json = args.output_dir / "replayed-summary.json"
    out_json.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"\nSaved replayed summary: {out_json} (wall time: {receipt['total_wall_sec']}s)", flush=True)

    if args.save_meshes:
        mesh_path = args.output_dir / "meshes_cache.pkl"
        with mesh_path.open("wb") as f:
            pickle.dump({
                "chars": {
                    "lumine_hair_cap": m_lum_cap,
                    "lumine_full_hair": m_lum_full,
                    "ningguang_upper_hair": m_nin_upper,
                }
            }, f)
        print(f"Saved mesh cache: {mesh_path}", flush=True)

    if args.verify_against and str(args.verify_against):
        frozen = json.loads(args.verify_against.read_text())
        ver = verify_known_geometry_replay(receipt, frozen, study=HERE)
        ver_record = {
            "replay_timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "solver_sha256": solver_sha,
            "driver_sha256": receipt["driver_sha256"],
            "eval_kit_sha256": receipt["eval_kit_sha256"],
            "external_inputs_verified": receipt["external_inputs_verified"],
            "total_wall_sec": receipt["total_wall_sec"],
            "verification": ver,
        }
        ver_path = args.output_dir / "replay-verification.json"
        ver_path.write_text(json.dumps(ver_record, indent=2) + "\n")
        print("VERIFICATION PASSED:", json.dumps(ver, indent=2), flush=True)


if __name__ == "__main__":
    main()
