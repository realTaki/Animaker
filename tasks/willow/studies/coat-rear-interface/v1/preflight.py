import sys,json,hashlib,collections,time
from pathlib import Path
import numpy as np
R=Path(sys.argv[1]);W=Path(sys.argv[2]);src=Path(sys.argv[3]);sys.path.insert(0,str(R/'base/qa'))
from posed_glb import PosedGLB
from strict_crossing_gate import exact,cross_exact
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(src)=='8f8adb736ff2d46e373c7241f27f4df12b873afa2e5a4c1814de0ac9cbea245e'
sel=['long coat tail R/0','long coat tail L/0','coat visible hem R1/0','coat visible hem L1/0']
poses=[('rest',0),('Willow_idle_turn_demo',1.),('Shared hand flex diagnostic',.6)]
M=PosedGLB(src)
def topo(P,F):
 x,iv=np.unique(P,axis=0,return_inverse=True);f=iv[F];q=x[f]
 n=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]);a=np.linalg.norm(n,axis=1)
 e=collections.defaultdict(list)
 for k,(i,j,l) in enumerate(f):
  for u,v in ((i,j),(j,l),(l,i)):e[tuple(sorted((int(u),int(v))))].append((k,u<v))
 unit=n/np.maximum(a,1e-30)[:,None];pairs=[(z[0],z[1])for z in e.values()if len(z)==2]
 return dict(V=len(x),T=len(f),zero=int((a<=1e-13).sum()),open=sum(len(z)==1 for z in e.values()),over=sum(len(z)>2 for z in e.values()),
   wrong=int(sum(b==d for (i,b),(j,d) in pairs)),fold170=int(sum(float(unit[i]@unit[j])<np.cos(np.deg2rad(170)) for (i,b),(j,d) in pairs)),strict_self=len(exact(x,f,np.ones(len(f),bool))))
def check(model,pose):
 clip,t=pose;parts=model.parts()if clip=='rest'else model.parts(clip=clip,time=t);parts={p.name:p for p in parts};res={};pairs={}
 for n in sel:
  p=parts[n];res[n]=topo(p.points,p.triangles)
  lo=p.points.min(0);hi=p.points.max(0)
  for k,q in parts.items():
   if n==k or k in sel and k<n:continue
   if not ((q.points.max(0)>=lo)&(q.points.min(0)<=hi)).all():continue
   s=cross_exact(p.points,p.triangles,q.points,q.triangles)
   if len(s):pairs[' | '.join(sorted((n,k)))]=len(s)
 return dict(pose=clip,time=t,parts=res,cross_pairs=pairs,cross_total=sum(pairs.values()))
if __name__=='__main__':
 t=time.monotonic();r=[check(M,p)for p in poses]
 for a in r: print(a['pose'],a['parts'],a['cross_total'],a['cross_pairs'],flush=True)
 (W/'baseline-physical.json').write_text(json.dumps({'source_sha256':sha(src),'selected':sel,'poses':r,'scope':'Actual selected native self/strict context diagnostic, original fixed source; no candidate.'},indent=2,sort_keys=True)+'\n')
 print('elapsed',time.monotonic()-t)
