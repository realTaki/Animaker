"""Read real RGB camera observations; compare whole-region and interleaved abstention.
Three separate stages: prepare logical input/truth roster, freeze decisions, held evaluation.
No private raw geometry, source masks, or true query cameras used in prediction.
"""
from pathlib import Path
import argparse, json, math, time, hashlib
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from scipy import ndimage as nd
SHA={"lumine_dir":"037b540bcbb3134ddb1f878152c146bec6ac0e91b221dcd0adc93f2c514db684","dense":"8ac9c27019535d6c41e26d583bed3bed41b38bcd71fc132509663b9eb0901516","fischl_dir":"e2ac4128978b1caeb5d2c70a109a988e839a9787865ce1ec6776427fc460abeb","lumine_sheet":"c499edaa3e95936c402fca1e0a6c2ec69d36e482d24d82aa61e32766bcc9cf16","fischl_a_sheet":"291fc74448ad62c49e8bb9e659af653158b2c3feb44960ba64eaa323522f4b8f","fischl_b_sheet":"5a986fb8152163e021c6b0dc2d5b42351d5b982e198b601f30ccdb5c513ce337"}
ROWS=np.arange(.05,.98,.025)
BANDS=np.digitize(ROWS,[.30,.50,.72],right=False)
ARMS=("baseline","whole_region","interleaved")
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def dump(p,x):
 p=Path(p)
 with p.open("x") as f:json.dump(x,f,indent=2,allow_nan=False);f.write("\n")
def verified(p,s):
 if sha(p)!=s:raise ValueError(f"Unexpected SHA for {p.name}")
 return p
def nominal(y):return math.copysign(10*math.floor(abs(y)/10+.5),y)
def prepare(cfg,o):
 obs=[];truth={}; C={k:Path(v) for k,v in cfg.items()}
 def add(name,cohort,kind,key,p,s,y,*,yaw=None,elev=None,msk=None,panel=None):
  ident=f"{name}-{kind}-{len(obs):02d}"
  x=dict(id=ident,model=name,cohort=cohort,kind=kind,key=key,file=str(p),sha256=s,nominal_yaw=y)
  if panel is not None:x["panel"]=panel
  if kind=="template":x["template_yaw"]=float(y)
  if kind=="known":truth[ident]=dict(true_yaw=yaw,elevation=elev,domain="upright" if elev==0 else "actual_mixed_elevation",mask_or_semantic_file=msk[0],mask_sha256=msk[1])
  obs.append(x)
 L=C["lumine_dir"]; dense=load(verified(L/"dense_face_bare_chain/dense-camera-receipt.json",SHA["dense"]))
 r=load(verified(L/"camera-and-source-receipt.json",SHA["lumine_dir"]))
 assert r["source_sha256"]=="4ff5fbe182b1c16824cf5f661973b6d204281eb5cef58ad83edc26baf069d254"
 for v in dense["views"]:
  y=v["yaw_deg"]; f=v["observation_files"]["rgb"]
  if y not in (-55,-15,15,55):add("lumine","lumine_actual","template","rgb",L/f["file"],f["sha256"],float(y))
 for group in ("held_yaw","fit_mixed"):
  for v in r["groups"][group]["face_bare"]:
   y,e=v["yaw_deg"],v["elevation_deg"]; f=v["files"]
   if abs(y)>90:continue
   add("lumine","lumine_actual","known","rgb",L/f["image"]["path"],f["image"]["sha256"],float(nominal(y) if e==0 else y),yaw=y,elev=e,msk=(str(L/f["mask"]["path"]),f["mask"]["sha256"]))
 F=C["fischl_dir"]; f=load(verified(F/"camera-observation-receipt.json",SHA["fischl_dir"]))
 assert f["source_sha256"]=="6902ca6811b5251e594e0087e9bebaac699689bc784821c42013b2d14fd6ed5f"
 for v in f["views"]["identity_detail"]:
  y,e=v["yaw_deg"],v["elevation_deg"]; p=v["rgb"]; m=v["visible_semantic"]
  if abs(y)>90:continue
  if e==0 and abs(y)!=45:add("fischl","fischl_actual","template","rgb",F/p["path"],p["sha256"],float(y))
  else:add("fischl","fischl_actual","known","rgb",F/p["path"],p["sha256"],float(nominal(y) if e==0 else y),yaw=y,elev=e,msk=(str(F/m["path"]),m["sha256"]))
 for key,n,angles in [("lumine_sheet","lumine",[0,45,90,135,180,-135,-90,-45]),("fischl_a_sheet","fischl",[0,45,90,180,-90,-45,45,-45]),("fischl_b_sheet","fischl",[0,45,90,180,-90,-45,45,-45])]:
  for i,a in enumerate(angles):add(n,key,"generated",key,C[key],SHA[key],float(a),panel=i)
 for x in obs:verified(Path(x["file"]),x["sha256"])
 assert len(truth)==19, len(truth)
 assert sum(v["domain"]=="upright" for v in truth.values())==8
 assert sum(x["kind"]=="template" for x in obs)==38
 assert sum(x["kind"]=="generated" for x in obs)==24
 dump(o/"observations.json",{"schema":1,"observations":obs})
 dump(o/"truth_evaluation_only.json",truth)
 dump(o/"input-lock.json",{"observations_sha":sha(o/"observations.json"),"truth_sha":sha(o/"truth_evaluation_only.json"),"runner_sha":sha(__file__),"protocol_sha":sha(Path(__file__).with_name("protocol.md"))})
def openrgb(x):
 p=verified(Path(x["file"]),x["sha256"]); im=Image.open(p).convert("RGB")
 if "panel" in x:
  W,H=im.size;row,col=divmod(x["panel"],4)
  im=im.crop((round(col*W/4),round(row*H/2),round((col+1)*W/4),round((row+1)*H/2)))
  w,h=im.size;mx,my=max(2,int(.03*w)),max(2,int(.03*h));im=im.crop((mx,my,w-mx,h-my))
 return im
def mask_image(im):
 a=np.asarray(im,float)
 edge=np.concatenate([a[:4].reshape(-1,3),a[-4:].reshape(-1,3),a[:,:4].reshape(-1,3),a[:,-4:].reshape(-1,3)])
 bg=np.median(edge,axis=0);raw=np.max(abs(a-bg),axis=2)>18
 raw[:3]=False;raw[-3:]=False;raw[:,:3]=False;raw[:,-3:]=False
 lab,n=nd.label(raw,np.ones((3,3),bool));cnt=np.bincount(lab.ravel());cnt[0]=0
 if int(cnt.max())<100:return None
 m=lab==cnt.argmax();holes=nd.binary_fill_holes(m)&~m;LL,NN=nd.label(holes);counts=np.bincount(LL.ravel());counts[0]=10**9;m|=counts[LL]<9
 if m.mean()<.03 or m.mean()>.95:return None
 return m
def bounds(m):
 yy,xx=np.where(m);return int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())
def profile(m,H):
 if m is None:return np.full((len(ROWS),2),np.nan)
 x0,y0,x1,y1=bounds(m);center=(x0+x1)/2;out=[]
 for y in ROWS:
  j=int(round(y0+y*H));xx=np.flatnonzero(m[j]) if 0<=j<m.shape[0] else []
  out.append([(xx[0]-center)/H,(xx[-1]-center)/H] if len(xx)>1 else [np.nan,np.nan])
 return np.array(out,float)
def interp(angles,profs,y):
 if y in angles:return profs[angles.index(y)]
 k=int(np.searchsorted(angles,y));lo,hi=angles[k-1],angles[k];alpha=(y-lo)/(hi-lo);p,q=profs[k-1],profs[k]
 both=np.isfinite(p)&np.isfinite(q)
 return np.where(both,p*(1-alpha)+q*alpha,p if alpha<.5 else q)
def interleaved_drop(n,b):
 count=int((BANDS==b).sum()); idx=np.floor((np.arange(count)+.5)*n/count).astype(int);assert len(set(idx))==count
 return idx
def decision(m,H,angles,profs,nom):
 if m is None:return {"status":"ABSTAIN_MASK","nominal":nom,"chosen":{k:nom for k in ARMS},"accept":{k:False for k in ARMS}}
 p=profile(m,H); grid=np.arange(max(-90,nom-20),min(90,nom+20)+.001,.5)
 # All nominal yaws are exact .5deg grid entries.
 assert nom in grid
 templates=np.array([interp(angles,profs,y) for y in grid])
 validq=np.isfinite(p).all(1);validt=np.isfinite(templates).all(2);joint=validt&validq[None,:]
 mismatch=validt^validq[None,:];both_absent=~(validt|validq[None,:])
 d=np.where(joint,np.abs(templates-p[None,:,:]).mean(2),np.where(mismatch,.07,np.nan))
 def score(use):
  columns=d[:,use];n=np.sum(np.isfinite(columns),axis=1);s=np.divide(np.nansum(columns,axis=1),n,out=np.full(len(grid),np.inf),where=n>0)
  # At least two observed spatial bands with at least two jointly visible rows.
  ok=sum((joint[:,use & (BANDS==b)].sum(1)>=2).astype(int) for b in range(4))>=2
  s[~ok]=np.inf
  if not np.isfinite(s).any():return None,s
  i=int(np.argmin(s));near=grid[s<=s[i]+.003];return {"yaw":float(grid[i]),"score":float(s[i]),"near_span_deg":float(np.ptp(near))},s
 allrows=np.ones(len(ROWS),bool);full,sc=score(allrows)
 if full is None:return {"status":"ABSTAIN_SUPPORT","nominal":nom,"chosen":{k:nom for k in ARMS},"accept":{k:False for k in ARMS}}
 nomi=int(np.where(grid==nom)[0][0]);ns=float(sc[nomi]) if np.isfinite(sc[nomi]) else None
 # If nominal unsupported, no automatic acceptance.
 checks={"absolute_score":full["score"]<=.03,"margin":ns is not None and ns-full["score"]>=.0008,"ambiguity":full["near_span_deg"]<20.}
 base=all(checks.values()); sub={}
 for mode in ["whole_region","interleaved"]:
  vals=[]
  for b in range(4):
   use=allrows.copy()
   if mode=="whole_region":use[BANDS==b]=False
   else:use[interleaved_drop(len(ROWS),b)]=False
   q,_=score(use);vals.append(q)
  sensitivity=float(np.ptp([full["yaw"]]+[x["yaw"] for x in vals])) if all(x is not None for x in vals) else None
  sub[mode]={"leave_one":vals,"sensitivity_deg":sensitivity,"veto":sensitivity is None or sensitivity>4.}
 accept={"baseline":base,**{mode:base and not sub[mode]["veto"] for mode in sub}}
 return {"status":"EVALUATED","nominal":nom,"proposal":full,"nominal_score":ns,"checks":checks,"sensitivity":sub,"accept":accept,"chosen":{k:full["yaw"] if v else nom for k,v in accept.items()}}
def fit(o):
 lock=load(o/"input-lock.json");assert lock["observations_sha"]==sha(o/"observations.json") and lock["runner_sha"]==sha(__file__)
 rows=load(o/"observations.json")["observations"];start=time.monotonic(); masks={}; heights={}
 for x in rows:
  m=mask_image(openrgb(x));masks[x["id"]]=m
  if x["nominal_yaw"]==0 and ((x["kind"]=="template") or (x["kind"]=="generated" and x.get("panel")==0)):
   if m is None:raise ValueError("Missing frontal cohort anchor")
   b=bounds(m);heights[x["cohort"]]=b[3]-b[1]+1
 templates={}
 for n in ("lumine","fischl"):
  a=sorted([x for x in rows if x["kind"]=="template" and x["model"]==n],key=lambda x:x["template_yaw"])
  templates[n]=([x["template_yaw"] for x in a],[profile(masks[x["id"]],heights[x["cohort"]]) for x in a])
 res={}
 for x in rows:
  if x["kind"]=="template":continue
  if abs(x["nominal_yaw"])>90:
   res[x["id"]]={"status":"OUT_OF_DOMAIN","nominal":x["nominal_yaw"],"accept":{k:False for k in ARMS}};continue
  m=masks[x["id"]];H=heights[x["cohort"]];angs,profs=templates[x["model"]]
  res[x["id"]]=decision(m,H,angs,profs,float(x["nominal_yaw"]))
 dump(o/"fit-frozen.json",{"input_lock_sha":sha(o/"input-lock.json"),"source_sha":sha(__file__),"anchor_heights":heights,"seconds":time.monotonic()-start,"predictions":res})
 print("Frozen",len(res),"predictions",sha(o/"fit-frozen.json"),flush=True)
def evaluate(o):
 lock=load(o/"input-lock.json"); assert lock["truth_sha"]==sha(o/"truth_evaluation_only.json")
 frozen=load(o/"fit-frozen.json");assert frozen["input_lock_sha"]==sha(o/"input-lock.json") and frozen["source_sha"]==sha(__file__)
 truth=load(o/"truth_evaluation_only.json"); rows={x["id"]:x for x in load(o/"observations.json")["observations"]};p=frozen["predictions"]; known=[]
 for key,t in truth.items():
  x=rows[key]; q=p[key];prior=abs(q["nominal"]-t["true_yaw"])
  err=None if q.get("proposal") is None else abs(q["proposal"]["yaw"]-t["true_yaw"])
  cat="unobservable" if err is None else "beneficial" if prior-err>.5 else "harmful" if err-prior>.5 else "neutral"
  m=mask_image(openrgb(x));gt=np.array(Image.open(verified(Path(t["mask_or_semantic_file"]),t["mask_sha256"])))>0
  if gt.ndim==3:gt=gt.any(2)
  miou=None if m is None else float((m & gt).sum()/max(1,(m|gt).sum()))
  known.append(dict(id=key,model=x["model"],domain=t["domain"],true_yaw=t["true_yaw"],elevation=t["elevation"],nominal=q["nominal"],prior_error=prior,proposal=q.get("proposal"),proposal_error=err,category=cat,RGB_mask_iou=miou,accept=q["accept"],chosen=q["chosen"],chosen_error={k:abs(v-t["true_yaw"]) for k,v in q["chosen"].items()},sensitivity=q.get("sensitivity"),baseline_checks=q.get("checks")))
 def aggregate(known):
  return {a:{"n":len(known),"accepted":sum(z["accept"][a] for z in known),"beneficial_accepted":sum(z["accept"][a] and z["category"]=="beneficial" for z in known),"harmful_accepted":sum(z["accept"][a] and z["category"]=="harmful" for z in known),"chosen_MAE_deg":float(np.mean([z["chosen_error"][a] for z in known])),"prior_MAE_deg":float(np.mean([z["prior_error"] for z in known]))} for a in ARMS}
 groups={k:aggregate(v) for k,v in {"all":known,"upright":[x for x in known if x["domain"]=="upright"],"actual_mixed_elevation":[x for x in known if x["domain"]!="upright"],"lumine":[x for x in known if x["model"]=="lumine"],"fischl":[x for x in known if x["model"]=="fischl"]}.items()}
 A,B=groups["all"]["baseline"],groups["all"]["whole_region"];AU,BU=groups["upright"]["baseline"],groups["upright"]["whole_region"]
 gates={"harmful_baseline_present":A["harmful_accepted"]>0,"halve_harm":A["harmful_accepted"]>0 and B["harmful_accepted"]<=.5*A["harmful_accepted"],"retain_75pct_benefit":A["beneficial_accepted"]>0 and B["beneficial_accepted"]>=.75*A["beneficial_accepted"],"all_case_MAE_noninferior":B["chosen_MAE_deg"]<=A["chosen_MAE_deg"]+1e-12,"retain_75pct_clean_coverage":AU["accepted"]>0 and BU["accepted"]>=.75*AU["accepted"],"no_new_harm":not any(z["category"]=="harmful" and z["accept"]["whole_region"] and not z["accept"]["baseline"] for z in known)}
 gen={}
 for key in ("lumine_sheet","fischl_a_sheet","fischl_b_sheet"):
  cases=[dict(panel=x["panel"],**p[i]) for i,x in rows.items() if x["cohort"]==key]
  gen[key]={"n":len(cases),"supported":sum(z["status"]!="OUT_OF_DOMAIN" for z in cases),"accepted":{a:sum(z["accept"][a] for z in cases) for a in ARMS},"cases":cases}
 out={"freeze_sha":sha(o/"fit-frozen.json"),"known":known,"groups":groups,"gates":gates,"primary_pass":all(gates.values()),"generated":gen}
 dump(o/"result.json",out)
 print(json.dumps({"groups":groups,"gates":gates,"primary_pass":out["primary_pass"],"generated":{k:{q:v[q] for q in ("n","supported","accepted")}for k,v in gen.items()}},indent=2),flush=True)
def board(o):
 rows=load(o/"observations.json")["observations"];result=load(o/"result.json");pr=load(o/"fit-frozen.json")["predictions"];tr={z["id"]:z for z in result["known"]}
 cells=[x for x in rows if x["kind"]!="template"];font=ImageFont.truetype("DejaVuSans.ttf",12);title=ImageFont.truetype("DejaVuSans.ttf",17)
 W=1200;cw=150;ch=180;ncol=8;R=math.ceil(len(cells)/ncol)
 im=Image.new("RGB",(W,52+R*ch),(24,30,38));d=ImageDraw.Draw(im)
 d.text((10,5),"Q1/e2 actual source observations & genuine generated panels | yaw-only region abstention",font=title,fill="white")
 d.text((10,29),"Blue=A accepts; green=B accepts; orange=B veto; gray=prior/out-of-domain. Generated yaw unknown.",font=font,fill="#c5d0da")
 for i,x in enumerate(cells):
  z=pr[x["id"]];q=openrgb(x);q.thumbnail((146,124));col=i%ncol;row=i//ncol;ox=col*cw;oy=52+row*ch;im.paste(q,(ox+(cw-q.width)//2,oy))
  a=z["accept"]["baseline"];b=z["accept"]["whole_region"];color="#44d3b0" if b else "#e7a266" if a else "#9aa8b8"
  d.rectangle((ox+1,oy+1,ox+cw-2,oy+126),outline=color,width=2)
  nm=x["model"]+" actual" if x["kind"]=="known" else x["cohort"].replace("_sheet","")+" "+str(x["panel"])
  if x["id"] in tr:
   t=tr[x["id"]];label=f"true {t['true_yaw']:+g}/{t['elevation']:+g}"
  else:label="AI nominal "+str(x["nominal_yaw"])
  d.text((ox+3,oy+127),nm,font=font,fill="white");d.text((ox+3,oy+141),label,font=font,fill="#ccd6dd")
  if z.get("proposal"):
   v=z["sensitivity"]["whole_region"]["sensitivity_deg"];text=f"A {z['chosen']['baseline']:+g} B {z['chosen']['whole_region']:+g} / Δ{v:g}" if v is not None else "unsupported"
  else:text=z["status"]
  d.text((ox+3,oy+156),text,font=font,fill=color)
 im.save(o/"actual-sector-comparison.jpg",quality=86)
if __name__=="__main__":
 ap=argparse.ArgumentParser();ap.add_argument("stage",choices=["prepare","fit","evaluate","board"]);ap.add_argument("--config",type=Path);ap.add_argument("--output-dir",type=Path,required=True);a=ap.parse_args()
 if a.stage=="prepare":
  a.output_dir.mkdir(exist_ok=False);prepare(load(a.config),a.output_dir)
 elif a.stage=="fit":fit(a.output_dir)
 elif a.stage=="evaluate":evaluate(a.output_dir)
 else:board(a.output_dir)
