#!/usr/bin/env python3
"""
Standalone reproducible Q1/e4 -> Q3/e4 end-to-end demo on public repository AI 8-view sheets.
Requires ZERO private copyrighted game meshes or textures; pure CPU (~20-40 s/sheet).

Usage (from repository root):
    python3 researches/Q3/e4/run_ai_hair_demo.py
"""
import os
import sys
import json
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "researches", "Q1", "e4"))

import camera_audit as ca
from compositional_hair import fit_hair_arm, rasterize_mask_fast, export_grouped_obj

PUBLIC_SHEETS = [
    ("manju_head_hair", os.path.join(REPO, "scratch/manju/inputs/views/head-with-hair/generated-eight-view.png"),
     os.path.join(HERE, "manju_editable_demo.obj")),
    ("lumine_ai_head_hair", os.path.join(REPO, "references/hjt/generated/head-with-hair-eight-view-ai.png"),
     None),
]


def main():
    summary = {}
    for name, img_path, obj_out in PUBLIC_SHEETS:
        if not os.path.exists(img_path):
            print(f"[SKIP] Missing {img_path}")
            continue
        rgb = np.array(Image.open(img_path).convert("RGB"))
        panels96 = ca.extract_panels_2x4(rgb, target_size=96)
        audit = ca.audit_eight_view_sheet(panels96)
        panels128 = ca.extract_panels_2x4(rgb, target_size=128)
        masks_all = [p["mask"] for p in panels128]
        nom_yaws = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]
        cal_yaws = [
            ((float(pv.get("final_yaw_deg", pv.get("est_yaw_deg", nom_yaws[i]))) + 180.0) % 360.0) - 180.0
            for i, pv in enumerate(audit["per_view"])
        ]
        flipped = set(audit["conflicts"])
        clean_idx = [i for i in range(8) if i not in flipped]

        target = np.zeros(3, dtype=np.float64)
        scale = 96.0
        idx6 = [0, 1, 2, 7, 6, 4]
        raw_res = fit_hair_arm(
            [masks_all[i] for i in idx6],
            [((nom_yaws[i] + 180.0) % 360.0) - 180.0 for i in idx6],
            target, scale, size=128, arm="arm3_compositional", max_locks=6, hole_weight=0.30,
        )
        cal_masks = [masks_all[i] for i in clean_idx]
        cal_fit_yaws = [cal_yaws[i] for i in clean_idx]
        cal_res = fit_hair_arm(
            cal_masks, cal_fit_yaws, target, scale, size=128,
            arm="arm3_compositional", max_locks=6, hole_weight=0.30,
        )

        def eval_clean(tris_xyz):
            ious = []
            for m_gt, ydeg in zip(cal_masks, cal_fit_yaws):
                m_pr = rasterize_mask_fast(tris_xyz, target, scale, ydeg, 0.0, size=128, backface_cull=True)
                u = np.count_nonzero(m_gt | m_pr)
                ious.append(np.count_nonzero(m_gt & m_pr) / u if u > 0 else 0.0)
            return round(float(np.mean(ious)), 5), round(float(np.min(ious)), 5)

        r_mean, r_min = eval_clean(raw_res["tris_xyz"])
        c_mean, c_min = eval_clean(cal_res["tris_xyz"])
        if obj_out:
            export_grouped_obj(cal_res, obj_out)
        summary[name] = {
            "flipped_panels": sorted(list(flipped)),
            "clean_iou_raw": r_mean, "clean_iou_raw_min": r_min,
            "clean_iou_calibrated": c_mean, "clean_iou_calibrated_min": c_min,
            "gain": round(c_mean - r_mean, 5),
            "n_tris": cal_res["n_tris"], "n_locks": cal_res["n_active_locks"],
            "runtime_sec": cal_res["runtime_sec"],
        }
        print(
            f"{name:22s} | flips={sorted(list(flipped))} | Clean IoU: {r_mean:.4f} (min {r_min:.4f}) -> "
            f"{c_mean:.4f} (min {c_min:.4f}) (+{c_mean - r_mean:.4f}) | T={cal_res['n_tris']} (lk={cal_res['n_active_locks']}) | {cal_res['runtime_sec']:.1f}s"
        )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
