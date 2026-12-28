#!/usr/bin/env python3
"""Post-review mechanism ablation on Ningguang (10000027) upper_hair.

Disentangles the package-level changes bundled in Arm 4 without modifying the frozen solver
`compositional_hair.py` (SHA256 ee22a09eb81529191a4c90b787c163dfd29c62a8cdc8c890cec041a193870579).

Evaluates five explicitly separated factor combinations under the identical <= 1,680 T budget
and identical Fit6/Val2/Held11/Held8/3D protocol:
  1. arm3_ribbon_only       : crown_sep=False, use_3d_lock_seeds=False, allow_mass=False (verified exact match to frozen Arm 3)
  2. ablation_crown_only    : crown_sep=True,  use_3d_lock_seeds=False, allow_mass=False
  3. ablation_crown_3dlocks : crown_sep=True,  use_3d_lock_seeds=True,  allow_mass=False
  4. ablation_mass_only     : crown_sep=False, use_3d_lock_seeds=True,  allow_mass=True
  5. arm4_multi_primitive   : crown_sep=True,  use_3d_lock_seeds=True,  allow_mass=True  (verified exact match to frozen Arm 4)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import compositional_hair as ch
from hjt_eval_kit import load_ningguang_subsets, sample_surface_points, symmetric_surface_metrics
from run_known_geometry_eval import (
    FIT_YAWS,
    HELD11_CAMS,
    HELD8_CAMS,
    SURFACE_SAMPLES,
    SURFACE_SEED,
    VAL_CAMS,
    eval_camera_split,
    structural_census,
)
from verify_replay import sha256_file


def fit_hair_factorized(
    fit_masks,
    fit_yaws,
    target,
    scale,
    *,
    crown_sep: bool,
    use_3d_lock_seeds: bool,
    allow_mass: bool,
    size: int = 128,
    max_tris_budget: int = 1680,
    max_layer2_parts: int = 9,
    hole_weight: float = 0.40,
):
    """Exact factorized mirror of frozen `compositional_hair.fit_hair_arm_v3` Layer 1/2/3."""
    t0 = time.perf_counter()
    fit_holes = [ch.extract_significant_holes(m, min_area=max(12, int(size * size * 0.0008)), min_frac=0.04) for m in fit_masks]
    env = ch.infer_mask_only_envelope(fit_masks, fit_yaws, target, scale, size=size)

    open_arch = True
    nape_lining = True
    n_rings, n_az = 15, 34
    n_p = 18
    p_best = np.zeros(n_p, dtype=np.float64)
    p_best[14] = 0.12
    p_best[15] = 0.05
    p_best[16] = 0.30
    p_best[17] = 0.00

    def eval_shell(p):
        s_tris, n_tris, info = ch.build_radial_shell_mesh(
            env, p, open_front_arch=open_arch, include_nape_lining=nape_lining,
            crown_core_separate=crown_sep, n_rings=n_rings, n_az=n_az,
        )
        comb = np.concatenate([s_tris, n_tris], axis=0) if len(n_tris) > 0 else s_tris
        preds = [ch.rasterize_mask_fast(comb, target, scale, y, 0.0, size=size, backface_cull=True) for y in fit_yaws]
        loss, iou, hf = ch.score_masks(preds, fit_masks, fit_holes, hole_weight=hole_weight)
        return loss, iou, hf, s_tris, n_tris, preds, info

    best_loss, best_iou, best_hf, shell_tris, nape_tris, shell_preds, best_info = eval_shell(p_best)
    eval_cnt = 1

    steps = np.array([
        0.07, 0.07, 0.06, 0.06, 0.05, 0.07,
        0.06, 0.06, 0.05, 0.05, 0.04, 0.04,
        0.04, 0.07,
        0.16, 0.08, 0.55, 0.06,
    ], dtype=np.float64)

    param_order = [14, 15, 17, 16, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
    for r_idx in range(3):
        sr = 0.5 ** r_idx
        improved = False
        for k in param_order:
            st = steps[k] * sr
            for sgn in (+1.0, -1.0):
                p_try = p_best.copy()
                p_try[k] += sgn * st
                loss, iou, hf, s_tr, n_tr, pr, inf = eval_shell(p_try)
                eval_cnt += 1
                if loss < best_loss - 1e-5:
                    best_loss, best_iou, best_hf = loss, iou, hf
                    p_best, shell_tris, nape_tris, shell_preds, best_info = p_try, s_tr, n_tr, pr, inf
                    improved = True
                    break
        if not improved and r_idx >= 1:
            break

    layer2_parts = []
    used_tris = best_info["shell_tris"] + best_info["nape_tris"]
    l_steps = np.array([0.12, 0.08, 0.12, 0.14, 0.045, 0.07, 0.045], dtype=np.float64)
    m_steps = np.array([0.06, 0.06, 0.06, 0.05, 0.05, 0.05, 0.30, 0.25, 0.18], dtype=np.float64)

    def union_masks(base_list, extra_list):
        return [a | b for a, b in zip(base_list, extra_list)]

    def render_part(kind, pvec):
        if kind == "lock":
            tr = ch.build_editable_lock_ribbon(env, pvec, n_seg=6, n_prof=4)
        else:
            tr = ch.build_editable_volumetric_mass(env, pvec, n_lat=5, n_lon=10)
        pr = [ch.rasterize_mask_fast(tr, target, scale, y, 0.0, size=size, backface_cull=True) for y in fit_yaws]
        return tr, pr

    curr_preds = list(shell_preds)
    for _step in range(max_layer2_parts):
        rem_tris = max_tris_budget - used_tris
        if rem_tris < 44:
            break

        lock_cands = ch.propose_lock_from_residual_2d(env, curr_preds, fit_masks, fit_yaws, target, scale, size=size)
        mass_cands = []
        if allow_mass or use_3d_lock_seeds:
            m_props, l3_props = ch.propose_3d_residual_primitives(env, curr_preds, fit_masks, fit_yaws, target, scale, size=size)
            if allow_mass and rem_tris >= 80:
                mass_cands = m_props
            if use_3d_lock_seeds:
                for lp3 in l3_props:
                    if all(abs(ch._ang_diff(lp3[0], u[0])) > 0.14 or abs(lp3[1] - u[1]) > 0.12 for u in lock_cands):
                        lock_cands.append(lp3)
                lock_cands = lock_cands[:4]

        if not lock_cands and not mass_cands:
            break

        best_cand = None
        for lp_init in lock_cands:
            lp = lp_init.copy()
            tr, pr = render_part("lock", lp)
            c_loss, c_iou, c_hf = ch.score_masks(union_masks(curr_preds, pr), fit_masks, fit_holes, hole_weight=hole_weight)
            eval_cnt += 1
            for r_idx in range(3):
                sr = 0.5 ** r_idx
                for pk in (0, 2, 5, 1, 3, 4, 6):
                    st = l_steps[pk] * sr
                    for sgn in (+1.0, -1.0):
                        lp_t = lp.copy()
                        lp_t[pk] += sgn * st
                        tr_t, pr_t = render_part("lock", lp_t)
                        loss_t, iou_t, hf_t = ch.score_masks(union_masks(curr_preds, pr_t), fit_masks, fit_holes, hole_weight=hole_weight)
                        eval_cnt += 1
                        if loss_t < c_loss - 1e-5:
                            c_loss, c_iou, c_hf = loss_t, iou_t, hf_t
                            lp, tr, pr = lp_t, tr_t, pr_t
                            break
            d_loss = best_loss - c_loss
            if d_loss >= 0.0007:
                adj = d_loss
                if best_cand is None or adj > best_cand[0]:
                    best_cand = (adj, c_loss, c_iou, c_hf, "lock", lp, tr, pr)

        for mp_init in mass_cands:
            mp = mp_init.copy()
            tr, pr = render_part("mass", mp)
            c_loss, c_iou, c_hf = ch.score_masks(union_masks(curr_preds, pr), fit_masks, fit_holes, hole_weight=hole_weight)
            eval_cnt += 1
            for r_idx in range(3):
                sr = 0.5 ** r_idx
                for pk in (0, 1, 2, 3, 4, 5, 6, 7, 8):
                    st = m_steps[pk] * sr
                    for sgn in (+1.0, -1.0):
                        mp_t = mp.copy()
                        mp_t[pk] += sgn * st
                        tr_t, pr_t = render_part("mass", mp_t)
                        loss_t, iou_t, hf_t = ch.score_masks(union_masks(curr_preds, pr_t), fit_masks, fit_holes, hole_weight=hole_weight)
                        eval_cnt += 1
                        if loss_t < c_loss - 1e-5:
                            c_loss, c_iou, c_hf = loss_t, iou_t, hf_t
                            mp, tr, pr = mp_t, tr_t, pr_t
                            break
            d_loss = best_loss - c_loss
            if d_loss >= 0.0015 and sum(1 for p in layer2_parts if p["kind"] == "mass") < 4:
                adj = d_loss / ((80.0 / 44.0) ** 0.45)
                if best_cand is None or adj > best_cand[0]:
                    best_cand = (adj, c_loss, c_iou, c_hf, "mass", mp, tr, pr)

        if best_cand is not None:
            _, c_loss, c_iou, c_hf, kind, pvec, tr, pr = best_cand
            layer2_parts.append({"kind": kind, "params": pvec, "tris": tr, "preds": pr})
            used_tris += len(tr)
            curr_preds = union_masks(curr_preds, pr)
            best_loss, best_iou, best_hf = c_loss, c_iou, c_hf
        else:
            break

    if layer2_parts:
        for r_idx in range(2):
            sr = 0.45 * (0.5 ** r_idx)
            for li in range(len(layer2_parts)):
                others = [m.copy() for m in shell_preds]
                for lj, part in enumerate(layer2_parts):
                    if lj != li:
                        others = union_masks(others, part["preds"])
                kind = layer2_parts[li]["kind"]
                pvec = layer2_parts[li]["params"].copy()
                step_vec = l_steps if kind == "lock" else m_steps
                order = (0, 2, 5, 3, 1, 4, 6) if kind == "lock" else (0, 1, 2, 3, 4, 5, 6, 7, 8)
                for pk in order:
                    st = step_vec[pk] * sr
                    for sgn in (+1.0, -1.0):
                        p_t = pvec.copy()
                        p_t[pk] += sgn * st
                        tr_t, pr_t = render_part(kind, p_t)
                        loss_t, iou_t, hf_t = ch.score_masks(union_masks(others, pr_t), fit_masks, fit_holes, hole_weight=hole_weight)
                        eval_cnt += 1
                        if loss_t < best_loss - 1e-5:
                            best_loss, best_iou, best_hf = loss_t, iou_t, hf_t
                            pvec = p_t
                            layer2_parts[li]["params"] = p_t
                            layer2_parts[li]["tris"] = tr_t
                            layer2_parts[li]["preds"] = pr_t
                            break

        all_l2_pr = [np.zeros((size, size), dtype=bool) for _ in fit_yaws]
        for part in layer2_parts:
            all_l2_pr = union_masks(all_l2_pr, part["preds"])

        for k in (14, 15, 17, 16, 0, 1, 6, 7, 12):
            st = steps[k] * 0.35
            for sgn in (+1.0, -1.0):
                p_try = p_best.copy()
                p_try[k] += sgn * st
                s_tr, n_tr, inf = ch.build_radial_shell_mesh(
                    env, p_try, open_front_arch=open_arch, include_nape_lining=nape_lining,
                    crown_core_separate=crown_sep, n_rings=n_rings, n_az=n_az,
                )
                comb = np.concatenate([s_tr, n_tr], axis=0) if len(n_tr) > 0 else s_tr
                s_pr = [ch.rasterize_mask_fast(comb, target, scale, y, 0.0, size=size, backface_cull=True) for y in fit_yaws]
                loss_t, iou_t, hf_t = ch.score_masks(union_masks(s_pr, all_l2_pr), fit_masks, fit_holes, hole_weight=hole_weight)
                eval_cnt += 1
                if loss_t < best_loss - 1e-5:
                    best_loss, best_iou, best_hf = loss_t, iou_t, hf_t
                    p_best, shell_tris, nape_tris, shell_preds, best_info = p_try, s_tr, n_tr, s_pr, inf
                    break

    masses_tris = [p["tris"] for p in layer2_parts if p["kind"] == "mass"]
    locks_tris = [p["tris"] for p in layer2_parts if p["kind"] == "lock"]
    all_parts = [shell_tris]
    if len(nape_tris) > 0:
        all_parts.append(nape_tris)
    all_parts.extend(masses_tris)
    all_parts.extend(locks_tris)
    full_tris = np.concatenate(all_parts, axis=0)
    elapsed = time.perf_counter() - t0
    return {
        "tris_xyz": full_tris,
        "n_tris": int(len(full_tris)),
        "shell_tris": int(best_info["shell_tris"]),
        "nape_tris": int(best_info["nape_tris"]),
        "n_active_masses": len(masses_tris),
        "n_active_locks": len(locks_tris),
        "n_controls": int(n_p + 9 * len(masses_tris) + 7 * len(locks_tris)),
        "crown_separated_top": bool(crown_sep and env["has_upper_protrusion"]),
        "eval_calls": eval_cnt,
        "runtime_sec": round(elapsed, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ningguang-fbx", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    identities = json.loads((HERE / "external-input-identities.json").read_text())
    solver_sha = sha256_file(HERE / "compositional_hair.py")
    assert solver_sha == identities["pinned_code"]["compositional_hair.py"]
    nin_sha = sha256_file(args.ningguang_fbx)
    assert nin_sha == identities["private_external_assets"]["ningguang_10000027"]["sha256"]

    nin = load_ningguang_subsets(str(args.ningguang_fbx))
    hm_tr = nin["parts"]["hair_main"][0]
    gt_tris = np.concatenate([hm_tr[hm_tr[:, :, 2].mean(axis=1) >= 1.36], nin["parts"]["hair_bun"][0]], axis=0)

    pts = gt_tris.reshape(-1, 3)
    bmin, bmax = pts.min(0), pts.max(0)
    target = 0.5 * (bmin + bmax)
    H_part = float(bmax[2] - bmin[2])
    span = float(np.max(bmax - bmin))
    scale128 = (128 * 0.80) / span
    scale640 = (640 * 0.80) / span

    fit_masks_128 = [ch.rasterize_mask_fast(gt_tris, target, scale128, y, 0.0, size=128, backface_cull=True) for y in FIT_YAWS]
    gt_pts_3d = sample_surface_points(gt_tris, n_samples=SURFACE_SAMPLES, seed=SURFACE_SEED)

    configs = [
        ("arm3_ribbon_only",       dict(crown_sep=False, use_3d_lock_seeds=False, allow_mass=False), "arm3_ribbon_only"),
        ("ablation_crown_only",    dict(crown_sep=True,  use_3d_lock_seeds=False, allow_mass=False), None),
        ("ablation_crown_3dlocks", dict(crown_sep=True,  use_3d_lock_seeds=True,  allow_mass=False), None),
        ("ablation_mass_only",     dict(crown_sep=False, use_3d_lock_seeds=True,  allow_mass=True),  None),
        ("arm4_multi_primitive",   dict(crown_sep=True,  use_3d_lock_seeds=True,  allow_mass=True),  "arm4_multi_primitive"),
    ]

    frozen = json.loads((HERE / "actual-summary.json").read_text())["ningguang_upper_hair"]["arms"]
    results = {}
    for name, flags, frozen_ref in configs:
        res = fit_hair_factorized(fit_masks_128, FIT_YAWS, target, scale128, **flags)
        pred_tris = res["tris_xyz"]
        val2_640 = eval_camera_split(gt_tris, pred_tris, target, scale640, VAL_CAMS, H_part, size=640)
        held11_640 = eval_camera_split(gt_tris, pred_tris, target, scale640, HELD11_CAMS, H_part, size=640)
        held8_640 = eval_camera_split(gt_tris, pred_tris, target, scale640, HELD8_CAMS, H_part, size=640)
        pr_pts_3d = sample_surface_points(pred_tris, n_samples=SURFACE_SAMPLES, seed=SURFACE_SEED)
        s3d_raw = symmetric_surface_metrics(gt_pts_3d, pr_pts_3d, H_part)
        rms = round(float(s3d_raw["sym_rms_over_H"]), 5)
        p95 = round(float(s3d_raw["sym_p95_over_H"]), 5)
        cen = structural_census(pred_tris, target)

        if frozen_ref is not None:
            ref = frozen[frozen_ref]
            assert res["n_tris"] == ref["n_tris"], f"{name} n_tris mismatch"
            assert res["eval_calls"] == ref["eval_calls"], f"{name} eval_calls mismatch"
            assert abs(held11_640["iou_mean"] - ref["held11_640"]["iou_mean"]) <= 1e-5, f"{name} held11 mismatch"
            assert abs(rms - ref["surface_3d"]["sym_rms_over_H"]) <= 1e-5, f"{name} 3D RMS mismatch"

        results[name] = {
            "flags": flags,
            "matches_frozen_endpoint": frozen_ref,
            "n_tris": res["n_tris"],
            "n_active_masses": res["n_active_masses"],
            "n_active_locks": res["n_active_locks"],
            "n_controls": res["n_controls"],
            "crown_separated_top": res["crown_separated_top"],
            "eval_calls": res["eval_calls"],
            "runtime_sec": res["runtime_sec"],
            "val2_iou": val2_640["iou_mean"],
            "val2_hf_pooled": val2_640["hole_fill_pooled"],
            "held11_iou": held11_640["iou_mean"],
            "held11_hf_pooled": held11_640["hole_fill_pooled"],
            "held11_hf_macro": held11_640["hole_fill_view_mean"],
            "held11_depth_over_H": held11_640["depth_mae_over_H_mean"],
            "held8_iou": held8_640["iou_mean"],
            "held8_hf_pooled": held8_640["hole_fill_pooled"],
            "held8_hf_macro": held8_640["hole_fill_view_mean"],
            "sym_rms_over_H": rms,
            "sym_p95_over_H": p95,
            "census": cen,
        }
        print(
            f"{name:24s} | T={res['n_tris']:4d} ({res['n_active_masses']}M/{res['n_active_locks']}L, ctrl={res['n_controls']:2d}) "
            f"| Val2={val2_640['iou_mean']:.4f} | Held11={held11_640['iou_mean']:.4f} (HF={held11_640['hole_fill_pooled']*100:.2f}%) "
            f"| Held8={held8_640['iou_mean']:.4f} | 3D RMS/H={rms:.5f} | {res['runtime_sec']:.1f}s",
            flush=True,
        )

    out_obj = {
        "experiment": "Q3/e5 post-review mechanism ablation on Ningguang (10000027) upper_hair",
        "solver_sha256": solver_sha,
        "ablation_script_sha256": sha256_file(Path(__file__)),
        "ningguang_fbx_sha256": nin_sha,
        "note": "Disentangles crown_sep (z_crown_top), 3D residual lock seeds, and 80T volumetric mass candidates without altering frozen compositional_hair.py. Endpoints arm3_ribbon_only and arm4_multi_primitive are asserted identical to actual-summary.json.",
        "variants": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out_obj, indent=2) + "\n")
    print(f"\nSaved mechanism ablation receipt to {args.output}")


if __name__ == "__main__":
    main()
