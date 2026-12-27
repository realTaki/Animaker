"""Actual standard GLB physical gaze regression. The optical layer targets
all have pure Head bind; test discrete neutral and combined expression
weights in actual decoded physical local coordinates, no camera."""
from pathlib import Path
import sys,json,hashlib
from itertools import combinations
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[4]/'base/qa'))
from topology_gate import GLB
from strict_crossing_gate import exact,cross_exact,mesh
p=Path(sys.argv[1]);out=Path(sys.argv[2]);g=GLB(p)
names=[q['name']for q in g.doc['nodes']if'mesh'in q];head='Explicit low polygon head'
eye=[n for n in names if n.startswith(('White of eye ','Iris dark limbus ','Iris blue ','Pupil ','Lower iris blush ','Upper specular light ','Physical eyelid ink ','Upper lid fold ','Warm eyebrow '))]
moving=[n for n in eye if 'GazeUp'in(g.sample(n,0)['morphs']or [])]
hair=[n for n in names if n in ('Cream crown','Inner scalp curtain')or n.endswith(' solid')]
assert len(eye)==18 and len(moving)==10 and len(hair)==20
for n in moving:
 a=g.sample(n,0);j=np.asarray(g.values(a['attrs']['JOINTS_0']));w=np.asarray(g.values(a['attrs']['WEIGHTS_0']));assert np.allclose(np.where(j==a['bones'].index('Head'),w,0).sum(1),1,rtol=0,atol=2e-6)
def geom(n,w):
 s=g.sample(n,0);ww={k:v for k,v in w.items()if k in (s['morphs']or [])};x,f=mesh(p,n,0,ww)[1:3];t=x[f];return x,f,t.min(1),t.max(1)
def cross(a,b):
 x,f,lo,hi=a;y,h,l,q=b;low=np.maximum(lo.min(0),l.min(0));high=np.minimum(hi.max(0),q.max(0))
 if np.any(low>high):return 0
 i=((hi>=low)&(lo<=high)).all(1);j=((q>=low)&(l<=high)).all(1);return len(cross_exact(x,f,y,h,selected_a=i,selected_b=j))if i.any()and j.any()else 0
tests=[{'GazeUp':v}for v in np.linspace(0,1,9)]
for root in ['Blink','CalmGaze','ClosedSmile','Joy']:
 tests.extend([{'GazeUp':.5,root:.5},{'GazeUp':1,root:1},{'GazeUp':1,root:.5}])
tests.extend([{'GazeUp':1,'CalmGaze':1,'ClosedSmile':1},{'GazeUp':1,'Blink':1,'Joy':.045},{'GazeUp':1,'Blink':1,'ClosedSmile':1}])
rows=[];hair_data={n:geom(n,{})for n in hair}
for w in tests:
 parts={n:geom(n,w)for n in [head,*eye]}
 hit={}
 for n in moving:
  x,f,_,_=parts[n];h=len(exact(x,f,np.ones(len(f),bool)))
  if h:hit[n+' | self']=h
 for a,b in combinations([head,*eye],2):
  if a not in moving and b not in moving:continue
  h=cross(parts[a],parts[b])
  if h:hit[a+' | '+b]=h
 for a in moving:
  for n,b in hair_data.items():
   h=cross(parts[a],b)
   if h:hit[a+' | '+n]=h
 r={'weights':{k:float(v)for k,v in w.items()},'strictHits':hit};rows.append(r);print(json.dumps(r),flush=True)
out.write_text(json.dumps({'assetSHA256':hashlib.sha256(p.read_bytes()).hexdigest(),'scope':'Actual ten GazeUp optical surfaces at nine standalone sampled weights and selected combinations. Actual head/eye vs shifted optical solids, optical self and 20 hair contacts. Not a full role simulation or continuous collision proof.','rows':rows},indent=2)+'\n')
assert not any(r['strictHits']for r in rows),'Physical gaze or selected combined expression failed'
