"""Closed-smile target is not permitted to drive the physical orbit into
the unchanged eye meshes, at nine smile weights and two combined states.
"""
import json,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[4]/'base/qa'))
from strict_crossing_gate import mesh,cross_exact
from topology_gate import GLB
p=Path(sys.argv[1]);g=GLB(p)
names=['White of eye ','Iris dark limbus ','Iris blue ','Pupil ','Lower iris blush ','Upper specular light ','Physical eyelid ink ','Upper lid fold ','Warm eyebrow ']
def sample(n,w,b):
 s=g.sample(n,0);m={k:v for k,v in [('ClosedSmile',w),('Blink',b)]if s['morphs'] and k in s['morphs']};return mesh(p,n,0,m)[1:3]
def run(wb):
 w,b=wb;h=sample('Explicit low polygon head',w,b);x,f=h;bounds=x[f];lo,hi=bounds.min(1),bounds.max(1)
 counts={}
 for name in [prefix+str(s)for s in [1,-1]for prefix in names]:
  y,ix=sample(name,w,b);lo2,hi2=y[ix].min((0,1)),y[ix].max((0,1));selected=((hi>=lo2)&(lo<=hi2)).all(1)
  n=len(cross_exact(x,f,y,ix,selected_a=selected))if selected.any()else 0
  if n:counts[name]=n
 row={'smile':w,'blink':b,'headOpticPairs':counts};print(json.dumps(row),flush=True);return row
with ThreadPoolExecutor(max_workers=2)as ex:rows=list(ex.map(run,[(i/8,0)for i in range(9)]+[(.5,.5),(1,1)]))
Path(sys.argv[2]).write_text(json.dumps(rows,indent=2)+'\n')
assert not any(r['headOpticPairs']for r in rows)
