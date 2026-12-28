#!/usr/bin/env python3
"""Current-layout adapter for the byte-frozen Q3/e5 generated-sheet runner.

The original solver, compare() and camera audit remain unchanged. The output
uses frozen historical source identities so the scientific receipt compares
exactly; resolved current paths are recorded separately in the replay proof.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
import math
import numpy as np
from PIL import Image
import run_ai_hair_demo as runner
from verify_replay import verify_ai_inputs,verify_ai_replay,sha256_file,ReplayMismatchError,TIMING_KEYS

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]

def replay_sheet(name, historical, path, *, capture=False):
    rgb=np.asarray(Image.open(path).convert("RGB"))
    audit=runner.ca.audit_eight_view_sheet(runner.ca.extract_panels_2x4(rgb,target_size=runner.AUDIT_SIZE))
    masks=[p["mask"] for p in runner.ca.extract_panels_2x4(rgb,target_size=runner.SIZE)]
    raw=[]
    def render(*args,**kwargs):
        pred=runner.rasterize_mask_fast(*args,**kwargs)
        raw.append(pred.copy())
        return pred
    try:
        result=runner.compare(masks,audit,**({"render":render} if capture else {}))
    except runner.Abstain as exc:
        result={"status":"ABSTAIN","reason":str(exc)}
    entry={"source":historical,"sha256":runner.sha256(path),"audit_status":audit.get("audit_status"),**result}
    if not capture or result["status"]!="EVALUATED":
        return entry,None
    per_panel={};idx=0
    for arm in result["arms"]:
        for gauge,offsets in (("nominal",[0]*8),("estimated",result["estimated_dx_128"])):
            for panel in runner.HELD_PANELS:
                pred=runner.ca.shift_x_2d(raw[idx],offsets[panel]);idx+=1;obs=masks[panel]
                iou=float(np.count_nonzero(obs&pred)/np.count_nonzero(obs|pred))
                recorded=next(v["iou"] for v in result["arms"][arm][f"held_{gauge}_gauge"]["views"] if v["panel"]==panel)
                if abs(iou-recorded)>1e-12:raise ValueError(f"Captured overlay IoU mismatch {name}/{arm}/{gauge}/{panel}")
                per_panel[(arm,gauge,panel)]=(obs,pred,iou)
    if idx!=len(raw):raise ValueError("Unexpected render count")
    return entry,{"rgb":rgb,"captured":per_panel}

def build_receipt(sheets):
    return json.loads(json.dumps({
        "protocol":"same-sheet geometry holdout (efb09d6 protocol); full-sheet camera audit",
        "fit_panels":list(runner.FIT_PANELS),"held_panels":list(runner.HELD_PANELS),
        "base_fit_options":runner.BASE_FIT_OPTIONS,"scale":runner.SCALE,
        "audit_size":runner.AUDIT_SIZE,"fit_size":runner.SIZE,
        "solver_sha256":runner.sha256(HERE/"compositional_hair.py"),
        "camera_auditor_sha256":runner.sha256(Path(runner.ca.__file__)),
        "runner_sha256":runner.sha256(HERE/"run_ai_hair_demo.py"),"sheets":sheets,
    },allow_nan=False))

def replay_status(live, frozen, *, repo=REPO, study=HERE):
    """Use the unchanged strict 1e-12 scientific gate; summarize all failures for diagnosis."""
    try:
        return verify_ai_replay(live,frozen,repo=repo,study=study,atol=1e-12)
    except ReplayMismatchError as exc:
        first=str(exc)
    differences=[]
    def walk(a,b,path):
        if isinstance(a,dict) and isinstance(b,dict):
            ka,kb=set(a)-TIMING_KEYS,set(b)-TIMING_KEYS
            if ka!=kb:
                differences.append({"path":path,"kind":"keys","missing":sorted(kb-ka),"extra":sorted(ka-kb)})
            for k in sorted(ka&kb):walk(a[k],b[k],path+"."+k)
        elif isinstance(a,list) and isinstance(b,list):
            if len(a)!=len(b):
                differences.append({"path":path,"kind":"length","live":len(a),"frozen":len(b)})
            for i,(x,y) in enumerate(zip(a,b)):walk(x,y,f"{path}[{i}]")
        elif type(a) is not type(b) or a!=b:
            if type(b) is float and type(a) in (float,int) and math.isfinite(a) and math.isfinite(b):
                d=abs(a-b)
                if d>1e-12:differences.append({"path":path,"kind":"float","live":a,"frozen":b,"abs_diff":d})
            else:
                differences.append({"path":path,"kind":"exact","live":a,"frozen":b})
    walk(live,frozen,"ai_receipt")
    iou=[d for d in differences if d.get("kind")=="float" and (d["path"].endswith("iou") or d["path"].endswith("mean_iou") or d["path"].endswith("min_iou"))]
    return {"status":"DRIFT","atol":1e-12,"first_mismatch":first,"differing_fields":len(differences),
            "differing_iou_fields":len(iou),"max_iou_abs_diff":max((d["abs_diff"] for d in iou),default=0.0),
            "differences":differences,"scope":"Diagnostic comparison only; strict scientific verification failed."}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    ref=json.loads((HERE/"corrected-sheet-receipt.json").read_text())
    resolved,_=verify_ai_inputs(ref,repo=REPO,study=HERE)
    # Fail if not all exact local sources before any fit or output creation.
    a.output_dir.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter();sheets={}
    for n,h in runner.PUBLIC_SHEETS:
        sheet,_=replay_sheet(n,h,resolved[n])
        sheets[n]=sheet
        print(n,sheet["status"],flush=True)
    live=build_receipt(sheets)
    (a.output_dir/"receipt.json").write_text(json.dumps(live,indent=2,allow_nan=False)+"\n")
    ver=replay_status(live,ref,repo=REPO,study=HERE)
    proof={"scope":"Actual live replay of all three frozen public AI sheets on the current task layout", "verification":ver,
           "resolved_paths":{n:str(p.relative_to(REPO)) for n,p in resolved.items()},
           "original_receipt_sha256":sha256_file(HERE/"corrected-sheet-receipt.json"),"live_receipt_sha256":sha256_file(a.output_dir/"receipt.json"),
           "runtime_sec":time.perf_counter()-start}
    (a.output_dir/"replay-verification.json").write_text(json.dumps(proof,indent=2,allow_nan=False)+"\n")
    print(json.dumps(proof,indent=2,allow_nan=False))
    if ver["status"]!="VERIFIED":raise SystemExit(1)
if __name__=="__main__":main()
