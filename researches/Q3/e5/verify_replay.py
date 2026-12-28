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

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
TIMING_KEYS = frozenset({"runtime_sec", "total_wall_sec"})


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

    if isinstance(frozen, int) and isinstance(live, int):
        if live != frozen:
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
    if check_disk_hashes:
        disk_checks = {
            "solver_sha256": sha256_file(study / "compositional_hair.py"),
            "runner_sha256": sha256_file(study / "run_ai_hair_demo.py"),
            "camera_auditor_sha256": sha256_file(repo / "researches/Q1/e4/camera_audit.py"),
        }
        for key, actual_sha in disk_checks.items():
            if actual_sha != frozen_receipt.get(key):
                raise ReplayMismatchError(f"Pinned code {key} mismatch: disk={actual_sha}, frozen={frozen_receipt.get(key)}")
            if live_receipt.get(key) != actual_sha:
                raise ReplayMismatchError(f"Live receipt {key} mismatch: live={live_receipt.get(key)}, disk={actual_sha}")

        for name, f_sheet in frozen_receipt["sheets"].items():
            src_path = repo / f_sheet["source"]
            if not src_path.is_file():
                raise ReplayMismatchError(f"Missing public sheet input: {f_sheet['source']}")
            disk_sha = sha256_file(src_path)
            if disk_sha != f_sheet["sha256"]:
                raise ReplayMismatchError(f"Sheet {name} SHA mismatch on disk: disk={disk_sha}, frozen={f_sheet['sha256']}")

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

    compare_keys = ("experiment", "solver_version", "solver_sha256", "cameras",
                    "lumine_hair_cap", "lumine_full_hair", "ningguang_upper_hair")
    live_sub = {k: live_summary[k] for k in compare_keys if k in live_summary}
    frozen_sub = {k: frozen_summary[k] for k in compare_keys if k in frozen_summary}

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
