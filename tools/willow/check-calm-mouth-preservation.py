"""A new optional eye shape must not break the previously verified true mouth
and neck connections or the fixed mandibular ink in calm/closed-smile poses."""
import sys,json,hashlib
from pathlib import Path
from collections import Counter
from itertools import combinations
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'base/qa'))
from topology_gate import GLB
from strict_crossing_gate import mesh,exact,cross_exact
p=Path(sys.argv[1]);g=GLB(p);name='Explicit low polygon head';s=g.sample(name,0);base=np.asarray(s['pos']);f=np.asarray(s['idx']).reshape(-1,3)
node=g.node(name);primitive=g.doc['meshes'][node['mesh']]['primitives'][0];calm=np.asarray(g.values(primitive['targets'][s['morphs'].index('CalmGaze')]['POSITION']))
ed=Counter(tuple(sorted((int(v[j]),int(v[(j+1)%3]))))for v in f for j in range(3));border=np.array(sorted({x for k,v in ed.items()if v==1 for x in k}));mouth=border[(base[border,1]>1.49)&(base[border,1]<1.54)&(base[border,2]>.1)];neck=border[base[border,1]<1.49]
assert len(mouth)==72 and len(neck)==128 and not np.any(calm[mouth]) and not np.any(calm[neck])
names=[name,'Mouth inner lip rim','Mouth pink cavity','Mouth upper tooth band','Fixed mandibular ink']
def part(n,w):
 a=g.sample(n,0);return mesh(p,n,0,{k:v for k,v in w.items()if a['morphs']and k in a['morphs']})[1:3]
def cross(a,b):
 x,f=a;y,h=b;A=x[f];B=y[h];lo=np.maximum(A.min((0,1)),B.min((0,1)));hi=np.minimum(A.max((0,1)),B.max((0,1)))
 if np.any(lo>hi):return 0
 i=((A.max(1)>=lo)&(A.min(1)<=hi)).all(1);j=((B.max(1)>=lo)&(B.min(1)<=hi)).all(1)
 return len(cross_exact(x,f,y,h,selected_a=i,selected_b=j))if i.any()and j.any()else 0
rows=[]
for w in [{'CalmGaze':1},{'CalmGaze':.5,'ClosedSmile':.5},{'CalmGaze':1,'ClosedSmile':1}]:
 parts={n:part(n,w)for n in names}
 hit={n+' | '+m:cross(parts[n],parts[m])for n,m in combinations(names,2)}
 assert not any(hit.values()),(w,hit)
 # Compare the Calm endpoint against the previous same ClosedSmile-only
 # pose's actual protected boundary positions, not nearest screen pixels.
 prev=part(name,{'ClosedSmile':w.get('ClosedSmile',0)})[0];assert np.array_equal(parts[name][0][mouth],prev[mouth])and np.array_equal(parts[name][0][neck],prev[neck])
 rows.append({'weights':w,'strictPairs':hit,'mouthBoundaryExact':True,'neckBoundaryExact':True});print(rows[-1],flush=True)
Path(sys.argv[2]).write_text(json.dumps({'assetSHA':hashlib.sha256(g.raw).hexdigest(),'mouthBoundary':len(mouth),'neckBoundary':len(neck),'rows':rows},indent=2)+'\n')
