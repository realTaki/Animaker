"""Exact ordinary-GLB mouth motion in the common rigid Head frame.
Actual matching material borders, all four mouth components, eleven states.
"""
import sys,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from itertools import combinations
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0,str(Path(__file__).resolve().parents[4]/'base/qa'))
from strict_crossing_gate import mesh,exact,cross_exact
from topology_gate import GLB
asset=Path(sys.argv[1]);g=GLB(asset);names=['Explicit low polygon head','Mouth inner lip rim','Mouth pink cavity','Mouth upper tooth band']
def sample(n,w,b):
 s=g.sample(n,0);m={k:v for k,v in [('ClosedSmile',w),('Blink',b)]if k in s['morphs']};return mesh(asset,n,0,m)[1:3]
def bd(p,f):
 e=Counter(tuple(sorted((int(t[i]),int(t[(i+1)%3]))))for t in f for i in range(3))
 return np.unique([i for k,c in e.items()if c==1 for i in k])
def verify_rigid(n,sel):
 s=g.sample(n,0);j=np.array(g.values(s['attrs']['JOINTS_0']))[sel];w=np.array(g.values(s['attrs']['WEIGHTS_0']))[sel]
 assert len(w) and np.allclose(np.where(j==s['bones'].index('Head'),w,0).sum(1),1,rtol=0,atol=2e-6),n
h0=sample(names[0],0,0);l0=sample(names[1],0,0)
mouth_ids=bd(*h0);q=cKDTree(h0[0][mouth_ids]).query(l0[0][:72]);assert q[0].max()<1e-7;mouth_ids=mouth_ids[q[1]]
verify_rigid(names[0],mouth_ids)
all_bound=bd(*h0);eye_ids=all_bound[h0[0][all_bound,1]>1.55];assert len(eye_ids)==144
assert np.array_equal(h0[0][eye_ids],sample(names[0],1,0)[0][eye_ids]),'Smile must leave existing physical eye aperture vertices exact'
for n in names[1:]:verify_rigid(n,np.arange(len(sample(n,0,0)[0])))
def run(wb):
 w,b=wb;parts=[sample(n,w,b)for n in names];h,l,p,t=parts
 a=max(cKDTree(h[0][mouth_ids]).query(l[0][:72])[0])
 pbd=p[0][bd(*p)];tbd=t[0][bd(*t)];lbd=l[0][72:];seams=max(a,cKDTree(np.vstack((pbd,tbd))).query(lbd)[0].max(),cKDTree(np.vstack((lbd,tbd))).query(pbd)[0].max(),cKDTree(np.vstack((lbd,pbd))).query(tbd)[0].max())
 cent=h0[0][h0[1]].mean(1);roi=(cent[:,1]>1.46)&(cent[:,1]<1.55)&(cent[:,2]>.075);masks=[roi,*[np.ones(len(p[1]),bool)for p in parts[1:]]]
 counts={}
 for i,(x,f) in enumerate(parts):counts[names[i]]=len(exact(x,f,np.ones(len(f),bool)if i!=0 or w in (0,.5,1) else roi))
 for i,j in combinations(range(4),2):counts[names[i]+' | '+names[j]]=len(cross_exact(*parts[i],*parts[j],selected_a=masks[i],selected_b=masks[j]))
 minarea=min(float(np.linalg.norm(np.cross(x[f[:,1]]-x[f[:,0]],x[f[:,2]]-x[f[:,0]]),axis=1).min())for x,f in parts)
 loop=l[0][:72];x=loop[:,0];y=loop[:,1];u=np.abs(x)/max(np.abs(x));high=y[u>.82].mean();low=y[u<.18].mean()
 gaps=[]
 for q in np.linspace(x.min()+.05*np.ptp(x),x.max()-.05*np.ptp(x),51):
  yy=[]
  for a0,b0 in zip(loop,np.roll(loop,-1,axis=0)):
   if min(a0[0],b0[0])<=q<max(a0[0],b0[0]):yy.append(a0[1]+(b0[1]-a0[1])*(q-a0[0])/(b0[0]-a0[0]))
  if len(yy)>=2:gaps.append(max(yy)-min(yy))
 assert len(gaps)>40
 r={'eyeRimsUnchanged':True,'gapMedianMm':float(np.median(gaps)*1000),'gapMaxMm':float(max(gaps)*1000),'smile':w,'blink':b,'strict':counts,'seamM':seams,'minDoubleArea':minarea,'widthMm':1000*float(np.ptp(x)),'cornerLiftMm':1000*float(high-low),'totalHeightMm':1000*float(np.ptp(y))}
 print(json.dumps(r),flush=True);return r
with ThreadPoolExecutor(max_workers=2)as ex:rows=list(ex.map(run,[(i/8,0)for i in range(9)]+[(.5,.5),(1,1)]))
Path(sys.argv[2]).write_text(json.dumps(rows,indent=2)+'\n')
assert all(not any(r['strict'].values()) and r['seamM']<2e-7 and r['minDoubleArea']>1e-13 for r in rows)
assert rows[8]['cornerLiftMm']>3 and rows[8]['widthMm']>25
