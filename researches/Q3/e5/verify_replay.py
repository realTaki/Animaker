#!/usr/bin/env python3
"""Verify live Q3/e5 replays against frozen scientific receipts with explicit float tolerances.

Supports:
  1. Public AI-sheet holdout replay verification (`verify_ai_replay`) against `corrected-sheet-receipt.json`.
  2. Known-geometry 640px + 3D surface replay verification (`verify_known_geometry_replay`) against `actual-summary.json`.

Timings (`runtime_sec`, `total_wall_sec`) are excluded from equality checks; every pinned SHA256,
camera/audit decision, panel partition, discrete geometry count, and floating-point metric is compared.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any
from replay_inputs import resolve_sheet, EXPECTED_SHEETS

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
TIMING_KEYS = frozenset({"runtime_sec", "total_wall_sec"})


KNOWN_SECTIONS = ("experiment", "solver_version", "solver_sha256", "cameras",
                  "lumine_hair_cap", "lumine_full_hair", "ningguang_upper_hair")
KNOWN_ARMS = {"arm1_radial_closed", "arm2_arched_shell", "arm3_ribbon_only", "arm4_multi_primitive"}
KNOWN_SPLITS = {"fit6_640": 6, "val2_640": 2, "held11_640": 11, "held8_640": 8}


class ReplayMismatchError(AssertionError):
    """Raised when a replayed artifact diverges from its frozen receipt."""


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _compare_tree(
    live: Any,
    frozen: Any,
    *,
    path: str,
    atol: float,
    ignore_keys: frozenset[str],
    stats: dict[str, Any],
) -> None:
    if isinstance(frozen, dict):
        if not isinstance(live, dict):
            raise ReplayMismatchError(f"{path}: expected dict, got {type(live).__name__}")
        f_keys = {k for k in frozen if k not in ignore_keys}
        l_keys = {k for k in live if k not in ignore_keys}
        if f_keys != l_keys:
            missing = sorted(f_keys - l_keys)
            extra = sorted(l_keys - f_keys)
            raise ReplayMismatchError(f"{path}: key mismatch (missing={missing}, extra={extra})")
        for k in sorted(f_keys):
            _compare_tree(live[k], frozen[k], path=f"{path}.{k}", atol=atol, ignore_keys=ignore_keys, stats=stats)
        return

    if isinstance(frozen, (list, tuple)):
        if not isinstance(live, (list, tuple)) or len(live) != len(frozen):
            raise ReplayMismatchError(
                f"{path}: sequence length mismatch (live={len(live) if isinstance(live, (list, tuple)) else type(live).__name__}, frozen={len(frozen)})"
            )
        for i, (lv, fv) in enumerate(zip(live, frozen)):
            _compare_tree(lv, fv, path=f"{path}[{i}]", atol=atol, ignore_keys=ignore_keys, stats=stats)
        return

    if isinstance(frozen, bool) or isinstance(live, bool):
        if type(live) is not type(frozen) or live != frozen:
            raise ReplayMismatchError(f"{path}: bool mismatch (live={live!r}, frozen={frozen!r})")
        stats["checked_exact"] += 1
        return

    if isinstance(frozen, int):
        if type(live) is not int or live != frozen:
            raise ReplayMismatchError(f"{path}: int mismatch (live={live}, frozen={frozen})")
        stats["checked_exact"] += 1
        return

    if isinstance(frozen, (int, float)) and isinstance(live, (int, float)):
        if not (math.isfinite(float(live)) and math.isfinite(float(frozen))):
            raise ReplayMismatchError(f"{path}: non-finite number (live={live!r}, frozen={frozen!r})")
        diff = abs(float(live) - float(frozen))
        stats["checked_floats"] += 1
        if diff > stats["max_abs_diff"]:
            stats["max_abs_diff"] = diff
            stats["max_diff_path"] = path
        if diff > atol:
            raise ReplayMismatchError(f"{path}: float mismatch (live={live}, frozen={frozen}, |diff|={diff:.3e} > atol={atol:.1e})")
        return

    if live != frozen:
        raise ReplayMismatchError(f"{path}: value mismatch (live={live!r}, frozen={frozen!r})")
    stats["checked_exact"] += 1


def _validate_tolerance(atol: float) -> None:
    if isinstance(atol, bool) or not isinstance(atol, (int, float)) or not math.isfinite(atol) or atol < 0:
        raise ReplayMismatchError("Absolute tolerance must be finite and nonnegative")


def _require_keys(value: Any, keys, path: str) -> None:
    if not isinstance(value, dict) or not set(keys) <= value.keys():
        raise ReplayMismatchError(f"{path}: missing required scientific fields {sorted(set(keys) - set(value if isinstance(value, dict) else ())) }")


def _require_known_layout(summary: dict, label: str) -> None:
    _require_keys(summary, KNOWN_SECTIONS, label)
    if summary["experiment"] != "Q3/e5":
        raise ReplayMismatchError(f"{label}: wrong experiment")
    _require_keys(summary["cameras"], ("fit6_yaws", "val2", "held11", "held8"), label + ".cameras")
    for subset in KNOWN_SECTIONS[4:]:
        entry = summary[subset]
        _require_keys(entry, ("character", "gt_tris", "H_part_m", "gt_census", "arms"), label + "." + subset)
        if not isinstance(entry["arms"], dict) or set(entry["arms"]) != KNOWN_ARMS:
            raise ReplayMismatchError(f"{label}.{subset}: missing or unexpected arm")
        _require_keys(entry["gt_census"], ("n_tris", "inward_area_frac", "hit_rays", "multi_hit_rays", "multi_hit_frac"), label + "." + subset + ".gt_census")
        for name, arm in entry["arms"].items():
            path = f"{label}.{subset}.{name}"
            _require_keys(arm, ("arm", "n_tris", "shell_tris", "nape_tris", "n_active_masses", "n_active_locks", "n_controls", "named_editable_parts", "crown_separated_top", "eval_calls", *KNOWN_SPLITS, "surface_3d", "census"), path)
            _require_keys(arm["surface_3d"], ("sym_rms_over_H", "sym_p95_over_H", "gt_to_pred_rms_over_H", "pred_to_gt_rms_over_H", "raw_keys"), path + ".surface_3d")
            _require_keys(arm["census"], ("n_tris", "inward_area_frac", "hit_rays", "multi_hit_rays", "multi_hit_frac"), path + ".census")
            for split, n in KNOWN_SPLITS.items():
                q = arm[split]
                _require_keys(q, ("n_views", "iou_mean", "iou_min", "hole_views", "hole_total_px", "hole_fill_px", "hole_fill_pooled", "hole_fill_view_mean", "depth_mae_over_H_mean", "per_view"), path + "." + split)
                if q["n_views"] != n or not isinstance(q["per_view"], list) or len(q["per_view"]) != n:
                    raise ReplayMismatchError(f"{path}.{split}: wrong view count")
                for row in q["per_view"]:
                    _require_keys(row, ("yaw", "elev", "iou", "hole_px", "hole_fill_px", "hole_fill_rate", "depth_mae_over_H"), path + "." + split + ".per_view")


def verify_ai_inputs(frozen_receipt: dict, *, repo: Path = REPO, study: Path = HERE, allow_missing: bool = False) -> tuple[dict, list]:
    """Verify code and the exact three historical source identities before fitting."""
    _require_keys(frozen_receipt, ("solver_sha256", "runner_sha256", "camera_auditor_sha256", "sheets"), "frozen_ai")
    expected_sheets = frozen_receipt["sheets"]
    if not isinstance(expected_sheets, dict) or set(expected_sheets) != set(EXPECTED_SHEETS):
        raise ReplayMismatchError("Unexpected/missing frozen public-sheet roster")
    for key, path in {
        "solver_sha256": study / "compositional_hair.py",
        "runner_sha256": study / "run_ai_hair_demo.py",
        "camera_auditor_sha256": repo / "researches/Q1/e4/camera_audit.py",
    }.items():
        if sha256_file(path) != frozen_receipt[key]:
            raise ReplayMismatchError(f"Pinned code {key} mismatch")
    resolved, missing = {}, []
    for name, historical in EXPECTED_SHEETS.items():
        f_sheet = expected_sheets[name]
        _require_keys(f_sheet, ("source", "sha256"), f"frozen_ai.sheets.{name}")
        if f_sheet["source"] != historical:
            raise ReplayMismatchError(f"Unexpected historical source identity for {name}")
        try:
            resolved[name] = resolve_sheet(repo, historical, f_sheet["sha256"])
        except FileNotFoundError:
            if not allow_missing:
                raise ReplayMismatchError(f"Missing public sheet input: {historical}") from None
            missing.append(name)
        except ValueError as exc:
            raise ReplayMismatchError(str(exc)) from exc
    return resolved, missing


AI_ARMS = {f"arm{number}_{mode}" for number in (3, 4) for mode in
           ("raw_nominal", "clean_nominal", "clean_camera_estimates")}


def _require_ai_layout(receipt: dict, label: str) -> None:
    _require_keys(receipt, ("protocol", "fit_panels", "held_panels", "base_fit_options", "scale", "audit_size", "fit_size", "solver_sha256", "runner_sha256", "camera_auditor_sha256", "sheets"), label)
    if not isinstance(receipt["sheets"], dict) or set(receipt["sheets"]) != set(EXPECTED_SHEETS):
        raise ReplayMismatchError(f"{label}: unexpected/missing public-sheet roster")
    for name, source in EXPECTED_SHEETS.items():
        path = label + ".sheets." + name
        q = receipt["sheets"][name]
        _require_keys(q, ("source", "sha256", "audit_status", "status", "clean_fit_panels", "conflicts", "nominal_yaws", "estimated_yaws", "estimated_dx_96", "estimated_dx_128", "accepted_continuous_refinement", "held_panels", "arms"), path)
        if q["source"] != source or q["status"] != "EVALUATED" or not isinstance(q["arms"], dict) or set(q["arms"]) != AI_ARMS:
            raise ReplayMismatchError(f"{path}: incomplete historical evaluated sheet")
        for name, arm in q["arms"].items():
            _require_keys(arm, ("solver_arm", "training_panels", "training_yaws", "training_observation_dx", "n_tris", "n_active_masses", "n_active_locks", "n_controls", "eval_calls", "held_nominal_gauge", "held_estimated_gauge"), path + "." + name)
            for gauge in ("held_nominal_gauge", "held_estimated_gauge"):
                g = arm[gauge]
                _require_keys(g, ("mean_iou", "min_iou", "views"), path + "." + name + "." + gauge)
                if not isinstance(g["views"], list) or len(g["views"]) != 2:
                    raise ReplayMismatchError(f"{path}.{name}.{gauge}: expected two held panels")
                for row in g["views"]:
                    _require_keys(row, ("panel", "yaw", "dx", "iou", "audit_conflict"), path + "." + name + "." + gauge)


def verify_ai_replay(
    live_receipt: dict[str, Any],
    frozen_receipt: dict[str, Any],
    *,
    repo: Path = REPO,
    study: Path = HERE,
    atol: float = 1e-12,
    check_disk_hashes: bool = True,
) -> dict[str, Any]:
    """Verify live public AI-sheet replay against frozen corrected-sheet-receipt.json."""
    _validate_tolerance(atol)
    _require_ai_layout(live_receipt, "live")
    _require_ai_layout(frozen_receipt, "frozen")
    if check_disk_hashes:
        verify_ai_inputs(frozen_receipt, repo=repo, study=study)

    stats = {"checked_exact": 0, "checked_floats": 0, "max_abs_diff": 0.0, "max_diff_path": None}
    _compare_tree(
        live_receipt,
        frozen_receipt,
        path="ai_receipt",
        atol=atol,
        ignore_keys=TIMING_KEYS,
        stats=stats,
    )
    return {
        "status": "VERIFIED",
        "atol": atol,
        "ignored_keys": sorted(TIMING_KEYS),
        **stats,
    }


def verify_known_geometry_replay(
    live_summary: dict[str, Any],
    frozen_summary: dict[str, Any],
    *,
    study: Path = HERE,
    atol: float = 1e-5,
    check_disk_hashes: bool = True,
) -> dict[str, Any]:
    """Verify known-geometry replay against frozen actual-summary.json (excluding timings and separate AI receipt block)."""
    _validate_tolerance(atol)
    _require_known_layout(live_summary, "live")
    _require_known_layout(frozen_summary, "frozen")
    if check_disk_hashes:
        disk_solver_sha = sha256_file(study / "compositional_hair.py")
        if disk_solver_sha != frozen_summary.get("solver_sha256"):
            raise ReplayMismatchError(
                f"Frozen solver SHA mismatch: disk={disk_solver_sha}, frozen={frozen_summary.get('solver_sha256')}"
            )
        if live_summary.get("solver_sha256") != disk_solver_sha:
            raise ReplayMismatchError(
                f"Live summary solver SHA mismatch: live={live_summary.get('solver_sha256')}, disk={disk_solver_sha}"
            )

    compare_keys = KNOWN_SECTIONS
    live_sub = {k: live_summary[k] for k in compare_keys}
    frozen_sub = {k: frozen_summary[k] for k in compare_keys}

    stats = {"checked_exact": 0, "checked_floats": 0, "max_abs_diff": 0.0, "max_diff_path": None}
    _compare_tree(
        live_sub,
        frozen_sub,
        path="known_geometry",
        atol=atol,
        ignore_keys=TIMING_KEYS,
        stats=stats,
    )
    return {
        "status": "VERIFIED",
        "atol": atol,
        "ignored_keys": sorted(TIMING_KEYS),
        "verified_sections": list(compare_keys),
        **stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("ai", "known"), required=True)
    parser.add_argument("--live", required=True, type=Path, help="Path to newly replayed JSON receipt")
    parser.add_argument("--frozen", type=Path, default=None, help="Path to frozen reference JSON receipt")
    parser.add_argument("--atol", type=float, default=None, help="Override absolute float tolerance")
    args = parser.parse_args()

    live = json.loads(args.live.read_text())
    if args.mode == "ai":
        frozen_path = args.frozen or (HERE / "corrected-sheet-receipt.json")
        frozen = json.loads(frozen_path.read_text())
        res = verify_ai_replay(live, frozen, atol=1e-12 if args.atol is None else args.atol)
    else:
        frozen_path = args.frozen or (HERE / "actual-summary.json")
        frozen = json.loads(frozen_path.read_text())
        res = verify_known_geometry_replay(live, frozen, atol=1e-5 if args.atol is None else args.atol)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
