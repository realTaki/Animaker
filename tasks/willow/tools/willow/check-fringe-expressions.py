"""Check the actual exported hair solids against visible cranium, optical and
mouth pieces at three authored expression endpoints, in the rest head frame.
The ten independently evaluated skeletal poses are a separate moving gate.
"""
import json,sys
from pathlib import Path
from itertools import product
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[4]/'base/qa'))
from strict_crossing_gate import mesh,cross_exact
from topology_gate import GLB
p=Path(sys.argv[1]);asset=GLB(p);names=[n['name']for n in asset.doc['nodes']if 'mesh'in n]
hair=[n for n in names if n in ('Cream crown','Inner scalp curtain')or n.endswith(' solid')]
eye=[n for n in names if n.startswith(('White of eye ','Iris dark limbus ','Iris blue ','Pupil ','Lower iris blush ','Upper specular light ','Physical eyelid ink ','Upper lid fold ','Warm eyebrow '))]
mouth=['Mouth inner lip rim','Mouth pink cavity','Mouth upper tooth band'];head='Explicit low polygon head';assert (len(hair),len(eye))==(20,18)
def part(n,weights):
 s=asset.sample(n,0);m={k:v for k,v in weights.items()if s['morphs']and k in s['morphs']}
 x,f=mesh(p,n,0,m)[1:3];t=x[f];return x,f,t.min(1),t.max(1)
rest=part(head,{});c=rest[0][rest[1]].mean(1);visible=(c[:,2]>.075)&(abs(c[:,0])<.115)&(c[:,1]>1.48)&(c[:,1]<1.650)
locks=[(n,part(n,{}))for n in hair]
def run(w):
 targets=[(n,part(n,w))for n in [head,*eye,*mouth]]
 out={}
 for (a,(x,f,lo,hi)),(b,(y,g,ll,hh))in product(targets,locks):
  mask=visible if a==head else np.ones(len(f),bool);low=np.maximum(lo[mask].min(0),ll.min(0));high=np.minimum(hi[mask].max(0),hh.max(0))
  if np.any(low>high):continue
  ix=mask&((hi>=low)&(lo<=high)).all(1);iy=((hh>=low)&(ll<=high)).all(1)
  if ix.any() and iy.any():
   n=len(cross_exact(x,f,y,g,selected_a=ix,selected_b=iy))
   if n:out[a+' | '+b]=n
 r={'weights':w,'strictVisibleFaceEyeMouthPairs':out};print(json.dumps(r),flush=True);return r
with ThreadPoolExecutor(max_workers=2)as pool:rows=list(pool.map(run,[{}, {'Joy':1}, {'Blink':1,'ClosedSmile':1},{'CalmGaze':.5},{'CalmGaze':1},{'CalmGaze':.5,'ClosedSmile':.5},{'CalmGaze':1,'ClosedSmile':1}]))
Path(sys.argv[2]).write_text(json.dumps(rows,indent=2)+'\n')
assert not any(r['strictVisibleFaceEyeMouthPairs']for r in rows)
