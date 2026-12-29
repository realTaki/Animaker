"""Strict actual posed GLB comparison: self crossings, hair/hair and hair/host
contacts. All coordinates are native physical metres; exact gate does not imply
minimum gap or swept collision.
"""
import argparse,json,hashlib,sys,time,itertools
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent.parent;R=Path(__import__('os').path.expandvars('${ANIMAKE_REPO}'))
sys.path.insert(0,str(R/'base/qa'));from posed_glb import PosedGLB
from strict_crossing_gate import exact,cross_exact
a=argparse.ArgumentParser();a.add_argument('--model',required=True,type=Path);a.add_argument('--output',required=True,type=Path);a.add_argument('--pose',default='rest');a.add_argument('--seconds',type=float,default=1.0);arg=a.parse_args()
model=PosedGLB(arg.model);new=any('Willow hair v2 |' in n for node,k,n,p in model.surfaces());oldhair={n for node,k,n,p in model.surfaces()if 85<=node<=117}
clip=None if arg.pose=='rest' else model.doc['animations'][0]['name'];ts=0 if clip is None else arg.seconds
parts=list(model.parts(clip=clip,time=ts));hair=[p for p in parts if p.name.startswith('Willow hair v2 |')or (not new and p.name in oldhair)];host=[p for p in parts if p not in [] and p.name not in {q.name for q in hair}]
assert len(hair)==33
st=time.monotonic();lookup={p.name:p for p in parts}
bounds={p.name:(p.points[p.triangles].min(1),p.points[p.triangles].max(1))for p in parts}
def cross(a,b):
 lo,hi=bounds[a.name];lb,hb=bounds[b.name];m=((hi>=lb.min(0))&(lo<=hb.max(0))).all(1);n=((hb>=lo.min(0))&(lb<=hi.max(0))).all(1)
 if not m.any()or not n.any():return np.empty((0,2),int)
 return cross_exact(a.points,a.triangles,b.points,b.triangles,selected_a=m,selected_b=n)
def row(a,b,x):
 # Contact witnesses are native triangle-centroid means, not a contact-point solver.
 ta=a.points[a.triangles[x[:,0]]].mean(1);tb=b.points[b.triangles[x[:,1]]].mean(1);y=(ta[:,1]+tb[:,1])/2
 return dict(a=a.name,b=b.name,count=len(x),upperScalpPairs=int((y>=1.63).sum()),midHeadPairs=int(((y>=1.45)&(y<1.63)).sum()),lowerPairs=int((y<1.45).sum()),witnessYMinMax=[float(y.min()),float(y.max())],firstPairs=x[:8].tolist())
selfrows=[];hairrows=[];hostrows=[]
for p in hair:
 q=exact(p.points,p.triangles,np.ones(len(p.triangles),bool))
 if len(q):selfrows.append(row(p,p,q))
for a,b in itertools.combinations(hair,2):
 q=cross(a,b)
 if len(q):hairrows.append(row(a,b,q))
for a in hair:
 for b in host:
  q=cross(a,b)
  if len(q):hostrows.append(row(a,b,q))
def total(x):return sum(r['count']for r in x)
out={'model_sha256':hashlib.sha256(arg.model.read_bytes()).hexdigest(),'pose':arg.pose,'clip':clip,'time':ts,'hair_count':len(hair),'hair_triangles':sum(len(p.triangles)for p in hair),'strict_self_pairs':total(selfrows),'strict_hair_hair_pairs':total(hairrows),'strict_hair_head_pairs':sum(r['count']for r in hostrows if r['b']=='head/0'),'strict_hair_eyes_mouth_pairs':sum(r['count']for r in hostrows if r['b']in ['eye.R/0','eye.L/0','mouth/0']),'strict_hair_other_host_pairs':sum(r['count']for r in hostrows if r['b']not in ['head/0','eye.R/0','eye.L/0','mouth/0']),'self_rows':selfrows,'hair_hair_rows':sorted(hairrows,key=lambda r:-r['count']),'hair_host_rows':sorted(hostrows,key=lambda r:-r['count']),'elapsed_seconds':time.monotonic()-st}
arg.output.write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items()if not k.endswith('rows')},indent=2))
