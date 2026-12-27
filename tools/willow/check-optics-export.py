"""Actual ordinary GLB fixed eye anatomy at neutral and Joy endpoints.
Verify all selected pieces in one rigid Head bind (so a common skeletal
transform cannot change the local contact result); no view-directed geometry,
no triangle exemptions. This is not a blink or continuous collision proof.
"""
import sys,json
from pathlib import Path
from itertools import combinations
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'base/qa'))
from strict_crossing_gate import mesh,exact,cross_exact
from topology_gate import GLB
path=Path(sys.argv[1]);asset=GLB(path)
expected=['White of eye ','Iris dark limbus ','Iris blue ','Pupil ','Lower iris blush ','Upper specular light ','Physical eyelid ink ','Upper lid fold ','Warm eyebrow ']
names=[n['name'] for n in asset.doc['nodes'] if 'mesh' in n]
def rigid(g,n,selected=None):
 s=g.sample(n,0);bones=s['bones'];assert bones and 'Head' in bones
 a=np.array(g.values(s['attrs']['JOINTS_0']));w=np.array(g.values(s['attrs']['WEIGHTS_0']))
 if selected is not None:a=a[selected];w=w[selected]
 assert np.isfinite(w).all() and len(w)>0 and np.allclose(np.where(a==bones.index('Head'),w,0).sum(1),1,rtol=0,atol=2e-6),n
for s in [1,-1]:
 for n in [p+str(s) for p in expected]:
  assert n in names,n;rigid(asset,n)
  if n.startswith('Iris blue'):
   x=asset.sample(n,0);color=np.array(asset.values(x['attrs']['COLOR_0']));assert np.all(np.isfinite(color)) and np.ptp(color[:,0])>.05
report={}
for w in (0,1):
 h=mesh(path,'Explicit low polygon head',0,{'Joy':w})[1:3];x,f=h;tri=x[f];c=tri.mean(1)
 sels=[(s*c[:,0]>.012)&(s*c[:,0]<.125)&(c[:,1]>1.556)&(c[:,1]<1.68)&(c[:,2]>.06) for s in [1,-1]]
 assert all(sel.any() for sel in sels)
 rigid(asset,'Explicit low polygon head',np.unique(f[np.logical_or.reduce(sels)]))
 result={'headSelf':len(exact(*h,np.ones(len(f),bool) if w==0 else np.logical_or.reduce(sels))),'eyeSelf':{},'headEye':{},'eyePair':{}}
 for s,sel in zip([1,-1],sels):
  group=[p+str(s) for p in expected];data={n:mesh(path,n,0)[1:3] for n in group}
  hmin,hmax=tri.min(1),tri.max(1)
  for n,(p,q) in data.items():
   result['eyeSelf'][n]=len(exact(p,q,np.ones(len(q),bool)))
   nt=p[q];lo=nt.min((0,1));hi=nt.max((0,1));hx=sel&((hmax>=lo)&(hmin<=hi)).all(1)
   result['headEye'][n]=len(cross_exact(p,q,*h,selected_b=hx)) if hx.any() else 0
  for a,b in combinations(group,2):
   A,fa=data[a];B,fb=data[b];ta=A[fa];tb=B[fb];low=np.maximum(ta.min((0,1)),tb.min((0,1)));high=np.minimum(ta.max((0,1)),tb.max((0,1)))
   if np.any(low>high):continue
   sa=((ta.max(1)>=low)&(ta.min(1)<=high)).all(1);sb=((tb.max(1)>=low)&(tb.min(1)<=high)).all(1)
   if sa.any() and sb.any():result['eyePair'][a+' | '+b]=len(cross_exact(A,fa,B,fb,selected_a=sa,selected_b=sb))
 assert not result['headSelf'] and all(not any(result[k].values()) for k in ['eyeSelf','headEye','eyePair']),result
 report[str(w)]=result
 print('Joy',w,'real head selection/18 optical parts strict intersection zero',flush=True)
if len(sys.argv)>2:Path(sys.argv[2]).write_text(json.dumps(report,indent=2)+'\n')
