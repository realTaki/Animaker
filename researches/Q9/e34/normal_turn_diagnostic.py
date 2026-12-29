"""Frozen-output adjacent actual selected physical face normal turns, descriptive only."""
import json,numpy as np
from collections import defaultdict
from constants import *
from dq_native import Wrist,held,PosedGLB
a=PosedGLB(SOURCE);b=PosedGLB(D/'private-B.glb');w=Wrist(a);_,ix,inv=np.unique(np.round(w.P,7),axis=0,return_index=True,return_inverse=True);G=inv[w.F];sel=w.sel[w.F].any(1);owners=defaultdict(list)
for i,f in enumerate(G):
 for u,v in zip(f,np.roll(f,-1)):owners[tuple(sorted((u,v)))].append(i)
pairs=np.array([r for r in owners.values()if len(r)==2 and (sel[r[0]]or sel[r[1]])])
out={'A':[],'B':[]}
for c,rr in held(a).items():
 for z in rr:
  for g,n in [(a,'A'),(b,'B')]:
   P=g.parts(only=(NAME,),clip=c,time=z['time'])[0].points[ix];N=np.cross(P[G[:,1]]-P[G[:,0]],P[G[:,2]]-P[G[:,0]]);l=np.linalg.norm(N,axis=1);valid=(l[pairs]>1e-15).all(1);p=pairs[valid];N/=np.maximum(l[:,None],1e-30);turn=np.rad2deg(np.arccos(np.clip(np.sum(N[p[:,0]]*N[p[:,1]],axis=1),-1,1)));out[n].extend(turn)
r={'actual_adjacent_edge_count':len(pairs),'A_p95_max_deg':np.percentile(out['A'],[95,100]).tolist(),'B_p95_max_deg':np.percentile(out['B'],[95,100]).tolist(),'scope':'Frozen output actual held key face normals, descriptive only; no new source fit or gate.'}
(D/'adjacent-turn-diagnostic.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
