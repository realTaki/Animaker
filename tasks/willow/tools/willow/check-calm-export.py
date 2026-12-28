"""Actual ordinary GLB physical calm-gaze geometry, no camera data and no
exceptions. The selected eye and moving skin vertices are all rigidly bound
to the same Head, so rest-space intersection counts retain their meaning
under a common evaluated Head transform. Combined closed-lip Smile is checked.
"""
import sys,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from collections import Counter
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[4]/'base/qa'))
from strict_crossing_gate import mesh,exact,cross_exact
from topology_gate import GLB
asset_path=Path(sys.argv[1]);asset=GLB(asset_path)
expected=['White of eye ','Iris dark limbus ','Iris blue ','Pupil ','Lower iris blush ','Upper specular light ','Physical eyelid ink ','Upper lid fold ','Warm eyebrow ']
weights=[0,.125,.25,.375,.5,.625,.75,.875,1]
def posed(n,w,joy):
 s=asset.sample(n,0);m={k:v for k,v in [('CalmGaze',w),('ClosedSmile',joy)] if s['morphs'] and k in s['morphs']}
 return mesh(asset_path,n,0,m)[1:3]
def rigid(n,selected=None):
 s=asset.sample(n,0);a=np.array(asset.values(s['attrs']['JOINTS_0']));w=np.array(asset.values(s['attrs']['WEIGHTS_0']))
 if selected is not None:a=a[selected];w=w[selected]
 assert len(w)>0 and s['bones'] and 'Head' in s['bones']
 assert np.allclose(np.where(a==s['bones'].index('Head'),w,0).sum(1),1,rtol=0,atol=2e-6),n
def cross(a,b,sa=None):
 x,f=a;y,g=b;ta=x[f];tb=y[g];a0=np.ones(len(f),bool) if sa is None else sa
 low=np.maximum(ta[a0].min((0,1)),tb.min((0,1)));high=np.minimum(ta[a0].max((0,1)),tb.max((0,1)))
 if np.any(low>high):return 0
 a0=a0&((ta.max(1)>=low)&(ta.min(1)<=high)).all(1);b0=((tb.max(1)>=low)&(tb.min(1)<=high)).all(1)
 return len(cross_exact(y,g,x,f,selected_a=b0,selected_b=a0)) if a0.any() and b0.any() else 0
base,tri=posed('Explicit low polygon head',0,0);edge=Counter(tuple(sorted((int(f[i]),int(f[(i+1)%3])))) for f in tri for i in range(3));loops=[]
graph={}
for (a,b),c in edge.items():
 if c==1:graph.setdefault(a,[]).append(b);graph.setdefault(b,[]).append(a)
assert all(len(n)==2 for n in graph.values())
seen=set()
for j in graph:
 if j in seen:continue
 l=[j];prev=j;i=graph[j][0]
 while i!=j:
  l.append(i);prev,i=i,next(k for k in graph[i]if k!=prev)
 seen.update(l);loops.append(l)
eyeLoops=[l for l in loops if len(l)==72 and base[l,1].mean()>1.56]
assert len(eyeLoops)==2
for l in eyeLoops:rigid('Explicit low polygon head',np.array(l))
for s in [1,-1]:
 for n in [a+str(s)for a in expected]:rigid(n)
def eye_gap(p,loop):
 q=p[loop];minx,maxx=q[:,0].min(),q[:,0].max();gaps=[]
 for x in np.linspace(minx+.05*(maxx-minx),maxx-.05*(maxx-minx),51):
  y=[]
  for a,b in zip(q,np.roll(q,-1,axis=0)):
   if min(a[0],b[0])<=x<max(a[0],b[0]):y.append(a[1]+(b[1]-a[1])*(x-a[0])/(b[0]-a[0]))
  if len(y)>=2:gaps.append(max(y)-min(y))
 assert len(gaps)>40
 return {'widthMm':1000*(maxx-minx),'medianOpeningMm':float(np.median(gaps)*1000),'maxOpeningMm':float(max(gaps)*1000)}
def run(pair):
 w,joy=pair;h=posed('Explicit low polygon head',w,joy);x,f=h;tri=x[f];cent=tri.mean(1)
 sel=[(s*cent[:,0]>.012)&(s*cent[:,0]<.125)&(cent[:,1]>1.55)&(cent[:,1]<1.68)&(cent[:,2]>.06) for s in [1,-1]]
 out={'calm':w,'closedSmile':joy,'headSelf':len(exact(*h,np.ones(len(f),bool) if w in [0,1] else np.logical_or.reduce(sel))),'eyeSelf':{},'headEye':{},'eyePair':{},'apertures':[eye_gap(x,l)for l in eyeLoops],'waterlines':[]}
 for s,roi in zip([1,-1],sel):
  group=[a+str(s) for a in expected];data={n:posed(n,w,joy)for n in group}
  lid,_=data['Physical eyelid ink '+str(s)];assert len(lid)==144
  out['waterlines'].append(eye_gap(lid,np.arange(0,len(lid),2)))
  for n,m in data.items():
   q=len(exact(*m,np.ones(len(m[1]),bool)))
   if q:out['eyeSelf'][n]=q
   q=cross(h,m)
   if q:out['headEye'][n]=q
  for a,b in combinations(group,2):
   q=cross(data[a],data[b])
   if q:out['eyePair'][a+' | '+b]=q
 print(json.dumps(out),flush=True);return out
with ThreadPoolExecutor(max_workers=2)as ex:report=list(ex.map(run,[(w,0)for w in weights]+[(.5,.5),(1,1)]))
if len(sys.argv)>2:Path(sys.argv[2]).write_text(json.dumps(report,indent=2)+'\n')
assert all(not r['headSelf'] and not any(r[k]for k in ('eyeSelf','headEye','eyePair'))for r in report)
# A real calm state substantially lowers the aperture without degeneracy.
assert all(0.45<end['medianOpeningMm']/start['medianOpeningMm']<0.87 for start,end in zip(report[0]['apertures'],report[8]['apertures']))
assert all(0.68<end['widthMm']/start['widthMm']<0.99 for start,end in zip(report[0]['apertures'],report[8]['apertures']))
