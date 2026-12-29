"""Descriptive original face topology after source STOP; not an alternate qualification or fit."""
from pathlib import Path
import numpy as np,json
from source import SOURCES,native,dump
D=Path(__file__).parent
out={}
for n in SOURCES:
    d=native(n);p,iv=np.unique(d['P'],axis=0,return_inverse=True);f=iv[d['F']]
    e=np.sort(np.vstack((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]])),axis=1);u,c=np.unique(e,axis=0,return_counts=True)
    out[n]={'exact_world_position_weld_vertices':len(p),'native_face_triangles':len(f),'exact_position_weld_edges':len(u),'boundary_edges':int(np.sum(c==1)),'nonmanifold_edges_gt2':int(np.sum(c>2)),'closed_edge_incidence':bool(np.all(c==2))}
    print(n,out[n])
dump(D/'source-context.json',{'scope':'Post-STOP descriptive source-only native face skin exact-position edge census (not changed gate); no candidate, no ray held distance replay.','sources':out})
