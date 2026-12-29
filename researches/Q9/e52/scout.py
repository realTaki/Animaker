"""Actual source native Willow sleeve topology read-only."""
from pathlib import Path
import sys,json,hashlib,collections
import numpy as np
C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB
D=Path(__file__).resolve().parent;S=C/'dist/willow/willow-wardrobe.glb';m=PosedGLB(S)
for node,_,name,p in m.surfaces():
 if name not in ('Bishop sleeve r/0','Bishop sleeve l/0'):continue
 at=p['attributes'];P0=m.array(at['POSITION']);F0=m.triangles(name,p);P,ix,inv,cnt=np.unique(P0,axis=0,return_index=True,return_inverse=True,return_counts=True);I=inv[F0]
 edges=collections.defaultdict(list)
 for fi,f in enumerate(I):
  for a,b in zip(f,np.roll(f,-1)):edges[tuple(sorted((int(a),int(b))))].append((int(a),int(b),fi))
 be=[z[0][:2]for z in edges.values()if len(z)==1];N=len(P);T=len(I)
 print(name,'raw',len(P0),'phys',N,'T',T,'Euler',N-len(edges)+T,'boundary',len(be),'attrs',list(at),'original raw tri first10',F0[:10].tolist(),'position first20 difference stats',np.quantile(np.linalg.norm(np.diff(P0,axis=0),axis=1),[0,.1,.5,.9,1]).tolist())
 # native raw grid evidence after comparing repeated triangle directed pattern to simple ring index stride
 steps=collections.Counter(abs(int(a)-int(b))for f in F0 for a,b in zip(f,np.roll(f,-1)))
 print('raw edge index offsets most common',steps.most_common(12))
 # Topology face row original index patterns by aligned 2-face pair.
 co=[]
 for a,b in zip(F0[::2],F0[1::2]):
  co.append(tuple((np.r_[a,b]-min(np.r_[a,b])).tolist()))
 print('consecutive native face pair offset patterns',collections.Counter(co).most_common(8))
