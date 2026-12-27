#!/usr/bin/env python3
"""
Standalone reproducible Q1/e4 audit runner on public repository AI 8-view sheets.
Requires ZERO private game meshes or raw source renders.
Usage:
    python3 researches/Q1/e4/run_ai_sheet_audit.py --output /tmp/q1-e4-replay.json
"""
import argparse, os, sys, json, hashlib
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
import camera_audit as ca

PUBLIC_SHEETS = [
    ("lumine_ai_head_hair", "references/hjt/generated/head-with-hair-eight-view-ai.png", "360deg_8view"),
    ("lumine_ai_face_shell", "references/hjt/generated/face-shell-eight-view-ai.png", "360deg_8view"),
    ("manju_head_hair", "scratch/manju/inputs/views/head-with-hair/generated-eight-view.png", "360deg_8view"),
    ("manju_head_bald", "scratch/manju/inputs/views/head-bald/generated-eight-view.png", "360deg_8view"),
    ("willow_head_hair", "scratch/willow/inputs/views/head-with-hair/generated-eight-view.png", "360deg_8view"),
    ("willow_head_bald", "scratch/willow/inputs/views/head-bald/generated-eight-view.png", "360deg_8view"),
    ("willow_head_bald_v2", "scratch/willow/inputs/views/head-bald/inferred-neutral-eight-view-v2.png", "360deg_8view"),
    ("pilot_head_hair_quarter_arc", "scratch/pilot/inputs/views/head-with-hair/head-eight-view.png", "quarter_arc_0_90"),
]

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="New receipt path")
    args = parser.parse_args()
    if os.path.exists(args.output):
        parser.error("--output must be a new file")
    out = {}
    for name, rel_path, sheet_type in PUBLIC_SHEETS:
        full = os.path.join(REPO, rel_path)
        if not os.path.exists(full):
            raise FileNotFoundError(rel_path)
        rgb = cv2.cvtColor(cv2.imread(full), cv2.COLOR_BGR2RGB)
        panels = ca.extract_panels_2x4(rgb, target_size=96)
        res = ca.audit_eight_view_sheet(panels)
        res["file"] = rel_path
        res["sha256"] = sha256_file(full)
        res["sheet_type"] = sheet_type
        res["eligible_for_orbit_estimates"] = sheet_type == "360deg_8view" and res["audit_status"] == "VALID"
        out[name] = res
        print(
            f"{name:28s} | status={res['audit_status']:23s} | conflicts={str(res['conflicts']):8s} | "
            f"MAP_gain={res['orbit_map_gain']:+5.2f} | LOVO={res['inlier_lovo_iou_nominal']:.4f}->{res['inlier_lovo_iou_refined']:.4f} | "
            f"{res['runtime_sec']:.2f}s"
        )
    out_path = args.output
    with open(out_path, "x") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {out_path}")

if __name__ == "__main__":
    main()
