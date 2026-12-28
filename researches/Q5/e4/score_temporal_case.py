"""Calculate frozen real-video reviewer agreement, thresholds, and gate."""
import argparse,hashlib,json,math
from pathlib import Path
from collections import Counter
import numpy as np
p=argparse.ArgumentParser()
for k in ("protocol","scores","author","qa","roster","out"):p.add_argument("--"+k,type=Path,required=True)
a=p.parse_args()
load=lambda x:json.loads(x.read_text())
sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
s=load(a.scores);A=load(a.author);B=load(a.qa);r=load(a.roster)
assert s["roster_sha256"]==A["roster_sha256"]==B["input_roster_sha256"]==sha(a.roster)
assert s["video_sha256"]==B["source_sha256"]==r["source_sha256"]
q1={(w["name"],*v["frames"]):v["label"] for w in A["windows"]for v in w["pairs"]}
q2={(w["name"],v["from"],v["to"]):v["label"] for w in B["windows"]for v in w["pairs"]}
source={(w["name"],*v):w["scope"] for w in r["windows"]for v in w["pairs"]}
assert set(q1)==set(q2)==set(source) and len(source)==105
rows=[]
for u in s["rows"]:
 key=(u["window"],*u["frames"]);x,y=q1[key],q2[key];assert u["scope"]==source[key]
 z="ordinary" if x in ("S","V") and y in ("S","V") else "J" if x==y=="J" else "U"
 rows.append(dict(window=key[0],frames=list(key[1:]),scope=u["scope"],author=x,qa=y,consensus=z,A=u["A"],B=u["B"],C=u["C"],C_min_coverage=u["C_min_coverage"]))
assert len(rows)==105 and len({(w["window"],*w["frames"])for w in rows})==105
train=[x for x in rows if x["scope"] in ("control","validation") and x["consensus"]=="ordinary"]
confirm=[x for x in rows if x["scope"]=="confirmation"]
discovery=next(x for x in rows if x["frames"]==[568,569]);assert discovery["consensus"]=="J"
result=dict(input_sha256={k:sha(getattr(a,k)) for k in ("protocol","scores","author","qa","roster")},raw_agreement={"exact":sum(x["author"]==x["qa"]for x in rows),"total":len(rows)},consensus_counts=Counter(x["consensus"]for x in rows),train_count=len(train),confirmation_count=len(confirm),discovery_count=sum(x["scope"]=="discovery"for x in rows),confirmation_consensus_counts=Counter(x["consensus"]for x in confirm),methods={})
for k in ("A","B","C"):
 tvals=[x[k]for x in train if x[k] is not None]
 threshold=float(np.quantile(tvals,.95,method="higher"))
 def pred(q):return "unknown" if q[k]is None else "alert" if q[k]>threshold else "ordinary"
 val=[x for x in confirm if x[k]is not None]
 neg=[x for x in confirm if x["consensus"]=="ordinary"];pos=[x for x in confirm if x["consensus"]=="J"]
 fp=[x["frames"]for x in neg if pred(x)=="alert"]
 dscore=discovery[k]
 result["methods"][k]=dict(threshold=threshold,calibration_count=len(tvals),calibration_false_alerts=sum(pred(x)=="alert"for x in train),confirmation_coverage=len(val)/len(confirm),confirmation_fp=len(fp),confirmation_fp_pairs=fp,confirmation_negatives=len(neg),confirmation_unknown=sum(pred(x)=="unknown"for x in confirm),confirmation_tp=sum(pred(x)=="alert"for x in pos),confirmation_positives=len(pos),discovery_score=dscore,discovery_prediction=pred(discovery),discovery_rank_all=1+sum(x[k]>dscore for x in rows if x[k]is not None) if dscore is not None else None,discovery_valid_coverage=discovery["C_min_coverage"] if k=="C" else None)
 for x in rows:x[k+"_decision"]=pred(x)
a0,c=result["methods"]["A"],result["methods"]["C"]
gate=dict(C_detects_discovery=(c["discovery_prediction"]=="alert"),C_false_alerts_reduce_50pct_and_at_least1=(a0["confirmation_fp"]-c["confirmation_fp"]>=1 and c["confirmation_fp"]<=.5*a0["confirmation_fp"]),C_confirmation_coverage_ge90pct=c["confirmation_coverage"]>=.90)
result["gate"]=gate;result["primary_pass"]=all(gate.values());result["held_sensitivity_identifiable"]=result["confirmation_consensus_counts"].get("J",0)>0
result["rows"]=rows
a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
print(json.dumps({k:v for k,v in result.items()if k!="rows"},indent=2))
