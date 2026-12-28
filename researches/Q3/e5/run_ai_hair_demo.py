#!/usr/bin/env python3
"""Compare Q3/e5 arms under corrected Q1/e4 camera handoff on public 2x4 generated sheets.

Follows the efb09d6 same-sheet geometry holdout protocol:
  - Full 8-view sheet participates in the Q1/e4 camera audit (honoring audit_status == "VALID").
  - Panels (3, 6) are withheld from ALL geometry fits (transductive same-sheet holdout).
  - Evaluates raw nominal, clean nominal, and clean camera-estimated arms for both
    arm3_ribbon_only and arm4_multi_primitive under both common held gauges
    (nominal and audit-estimated).
  - Requires ZERO private copyrighted game assets; pure CPU.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "researches/Q1/e4"))

import camera_audit as ca
from compositional_hair import fit_hair_arm_v3, rasterize_mask_fast, export_grouped_obj

PUBLIC_SHEETS = [
    ("manju_head_hair", "scratch/manju/inputs/views/head-with-hair/generated-eight-view.png"),
    ("lumine_ai_head_hair", "references/hjt/generated/head-with-hair-eight-view-ai.png"),
    ("pilot_head_hair", "scratch/pilot/inputs/views/head-with-hair/head-eight-view.png"),
]
NOMINAL_YAWS = tuple(float(i * 45) for i in range(8))
FIT_PANELS = (0, 1, 2, 4, 5, 7)
HELD_PANELS = (3, 6)
AUDIT_SIZE = 96
SIZE = 128
SCALE = 96.0
BASE_FIT_OPTIONS = dict(size=SIZE, max_tris_budget=1680, max_layer2_parts=9, hole_weight=0.30)


class Abstain(ValueError):
    """No common valid input for the planned comparison."""


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wrap(yaw):
    return (yaw + 180.0) % 360.0 - 180.0


def panel_set(values):
    values = list(values)
    if any(type(v) is not int or v not in range(8) for v in values) or len(set(values)) != len(values):
        raise Abstain("Invalid panel indices")
    return set(values)


def number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise Abstain("Expected finite camera estimate")
    return float(value)


def prepare_comparison(masks, audit):
    """Read actual Q1/e4 schema; convert horizontal offsets into the 128px fit raster."""
    if audit.get("audit_status") != "VALID":
        raise Abstain("Camera audit did not return VALID")
    if len(masks) != 8 or any(m.shape != (SIZE, SIZE) or m.dtype != bool or not m.any() for m in masks):
        raise Abstain("Expected eight nonempty Boolean masks")
    try:
        inliers = panel_set(audit["inliers"])
        conflicts = panel_set(audit["conflicts"])
        if inliers & conflicts or inliers | conflicts != set(range(8)):
            raise Abstain("Invalid conflict/inlier partition")
        rows = audit["per_view"]
        if len(rows) != 8 or panel_set(row["panel"] for row in rows) != set(range(8)):
            raise Abstain("Incomplete camera rows")
        corrected_yaws = [None] * 8
        dx96s = [None] * 8
        for row in rows:
            i = row["panel"]
            if number(row["nominal_yaw"]) != NOMINAL_YAWS[i]:
                raise Abstain("Camera rows use different nominal yaws")
            if row["status"] != ("INLIER" if i in inliers else "CONFLICT"):
                raise Abstain("Camera row disagrees with conflict partition")
            corrected_yaws[i] = wrap(number(row["estimated_yaw"]))
            dx96s[i] = number(row["estimated_dx"])
            if abs(dx96s[i]) > 12:
                raise Abstain("Camera offset outside Q1/e4 search range")
    except (KeyError, TypeError, AttributeError) as exc:
        raise Abstain("Incomplete camera audit schema") from exc
    clean = tuple(i for i in FIT_PANELS if i in inliers)
    if len(clean) < 4 or len({NOMINAL_YAWS[i] % 180 for i in clean}) < 3:
        raise Abstain("Fewer than four clean training panels or three nominal projection axes")
    dxs = [int(round(dx * SIZE / AUDIT_SIZE)) for dx in dx96s]

    corrected_masks = {}
    for i in clean:
        shifted = ca.shift_x_2d(masks[i], -dxs[i])
        if np.count_nonzero(shifted) != np.count_nonzero(masks[i]):
            raise Abstain("Offset clips training foreground")
        corrected_masks[i] = shifted

    return {
        "clean_fit_panels": clean,
        "conflicts": sorted(conflicts),
        "nominal_yaws": [wrap(y) for y in NOMINAL_YAWS],
        "estimated_yaws": corrected_yaws,
        "estimated_dx_96": dx96s,
        "estimated_dx_128": dxs,
        "corrected_masks": corrected_masks,
    }


def compare(masks, audit, *, fit=fit_hair_arm_v3, render=rasterize_mask_fast):
    """Compare raw/clean/camera-estimated fits for both arm3_ribbon_only and arm4_multi_primitive."""
    plan = prepare_comparison(masks, audit)
    target = np.zeros(3, dtype=np.float64)
    ny, ey, dx = plan["nominal_yaws"], plan["estimated_yaws"], plan["estimated_dx_128"]
    clean = plan["clean_fit_panels"]
    arm_specs = {
        "arm3_raw_nominal": ("arm3_ribbon_only", FIT_PANELS, masks, ny, False),
        "arm3_clean_nominal": ("arm3_ribbon_only", clean, masks, ny, False),
        "arm3_clean_camera_estimates": ("arm3_ribbon_only", clean, plan["corrected_masks"], ey, True),
        "arm4_raw_nominal": ("arm4_multi_primitive", FIT_PANELS, masks, ny, False),
        "arm4_clean_nominal": ("arm4_multi_primitive", clean, masks, ny, False),
        "arm4_clean_camera_estimates": ("arm4_multi_primitive", clean, plan["corrected_masks"], ey, True),
    }

    def evaluate(tris, yaws, offsets):
        values = []
        for i in HELD_PANELS:
            pred = render(tris, target, SCALE, yaws[i], 0.0, size=SIZE, backface_cull=True)
            pred = ca.shift_x_2d(pred, offsets[i])
            u = np.count_nonzero(masks[i] | pred)
            iou = float(np.count_nonzero(masks[i] & pred) / u)
            values.append({"panel": i, "yaw": yaws[i], "dx": offsets[i], "iou": iou,
                           "audit_conflict": i in plan["conflicts"]})
        scores = [v["iou"] for v in values]
        return {"mean_iou": float(np.mean(scores)), "min_iou": min(scores), "views": values}

    summary = {}
    for name, (solver_arm, ids, observations, yaws, uses_dx) in arm_specs.items():
        opts = dict(BASE_FIT_OPTIONS, arm=solver_arm)
        result = fit([observations[i] for i in ids], [yaws[i] for i in ids], target, SCALE, **opts)
        summary[name] = {
            "solver_arm": solver_arm,
            "training_panels": list(ids),
            "training_yaws": [yaws[i] for i in ids],
            "training_observation_dx": [-dx[i] if uses_dx else 0 for i in ids],
            **{k: result[k] for k in ("n_tris", "n_active_masses", "n_active_locks", "n_controls", "eval_calls", "runtime_sec")},
            "held_nominal_gauge": evaluate(result["tris_xyz"], ny, [0] * 8),
            "held_estimated_gauge": evaluate(result["tris_xyz"], ey, dx),
        }
    return {
        "status": "EVALUATED",
        **{k: v for k, v in plan.items() if k != "corrected_masks"},
        "accepted_continuous_refinement": audit.get("accepted_continuous_refinement"),
        "held_panels": list(HELD_PANELS),
        "arms": summary,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path, help="New directory for this run's receipt")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    report = {
        "protocol": "same-sheet geometry holdout (efb09d6 protocol); full-sheet camera audit",
        "fit_panels": list(FIT_PANELS),
        "held_panels": list(HELD_PANELS),
        "base_fit_options": BASE_FIT_OPTIONS,
        "scale": SCALE,
        "audit_size": AUDIT_SIZE,
        "fit_size": SIZE,
        "solver_sha256": sha256(HERE / "compositional_hair.py"),
        "camera_auditor_sha256": sha256(Path(ca.__file__)),
        "runner_sha256": sha256(Path(__file__)),
        "sheets": {},
    }
    for name, relative in PUBLIC_SHEETS:
        path = REPO / relative
        rgb = np.array(Image.open(path).convert("RGB"))
        audit = ca.audit_eight_view_sheet(ca.extract_panels_2x4(rgb, target_size=AUDIT_SIZE))
        masks = [p["mask"] for p in ca.extract_panels_2x4(rgb, target_size=SIZE)]
        try:
            result = compare(masks, audit)
        except Abstain as exc:
            result = {"status": "ABSTAIN", "reason": str(exc)}
        report["sheets"][name] = {"source": relative, "sha256": sha256(path),
                                   "audit_status": audit.get("audit_status"), **result}
    with (args.output_dir / "receipt.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
