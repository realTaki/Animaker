"""Reconcile frozen author + independent blind review for Q5/e3. No mesh arrays needed."""
import argparse, hashlib, json
from collections import Counter
from pathlib import Path

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def load(p):
    return json.loads(Path(p).read_text())

def score(author, qa, generation):
    cue_order=("patch", "ornament", "iris")
    assert len(author["views"]) == 8
    code={"correct":"C","contradictory":"X","unknown":"U"}
    label_to_arm=generation["arm_map"]
    assert set(label_to_arm.values())=={"A","B"}
    out={"arms":{}, "agreement":{"agreed":0,"total":0}}
    for lid, arm in label_to_arm.items():
        a=author["rows"][lid];q=qa["opaque_results"][lid]["cells"]
        assert len(a)==len(q)==8
        agreed=[];cells=[]
        for idx,(ar,qr) in enumerate(zip(a,q),1):
            assert qr["cell"]==idx
            s1=ar["states"];s2=[code[qr[k]] for k in cue_order]
            assert len(s1)==3 and all(x in ("C","X","U") for x in s1)
            res=[x if x==y else "U" for x,y in zip(s1,s2)]
            out["agreement"]["agreed"]+=sum(x==y for x,y in zip(s1,s2))
            out["agreement"]["total"]+=3
            agreed.extend(res)
            cells.append({"cell":idx,"nominal_yaw_elevation":qr["nominal_yaw_elevation"],"author":s1,"independent_QA":s2,"consensus":res,"broad_pose":qr["broad_pose"]})
        c=Counter(agreed)
        assert len(agreed)==24
        observable=c["C"]+c["X"]
        qmeta=qa["opaque_results"][lid]
        gross=max(sum(bool(x["gross_pose_mismatch"])for x in a),qmeta["gross_pose_conflicts"])
        duplicate=max(sum(bool(x["duplicate"])for x in a),qmeta["duplicate_cues_observed"])
        out["arms"][arm]={"opaque_id":lid,"cells":cells,"correct":c["C"],"contradictory":c["X"],"unknown":c["U"],"coverage":observable/24,"confirmed_conflicts_over_all":c["X"]/24,"confirmed_conflicts_over_observable":c["X"]/observable if observable else None,"cells_with_confirmed_conflict":sum("X" in x["consensus"]for x in cells),"gross_pose_conflicts":gross,"duplicate_cues":duplicate,"whole_reflection_assertions":qmeta["whole_reflection_asserted"]}
    a,b=out["arms"]["A"],out["arms"]["B"]
    gates={"at_least_two_fewer_confirmed_contradictions_B":a["contradictory"]-b["contradictory"]>=2,
           "B_no_more_unknown":b["unknown"]<=a["unknown"],
           "B_no_more_gross_pose_conflict":b["gross_pose_conflicts"]<=a["gross_pose_conflicts"],
           "B_no_more_duplicate":b["duplicate_cues"]<=a["duplicate_cues"]}
    out["gates"]=gates
    out["primary_pass"]=all(gates.values())
    out["floor_effect"]=a["contradictory"]<2
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--author",type=Path,required=True)
    p.add_argument("--qa",type=Path,required=True)
    p.add_argument("--generation",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    out=score(load(args.author),load(args.qa),load(args.generation))
    out["input_sha256"]={key:sha(getattr(args,key)) for key in ("author","qa","generation")}
    args.out.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in out.items() if k!="arms"},indent=2))
    for key,arm in out["arms"].items():
        print(key,{k:arm[k] for k in ("correct","contradictory","unknown","coverage","gross_pose_conflicts","duplicate_cues")})
if __name__=="__main__":
    main()
