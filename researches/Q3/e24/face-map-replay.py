"""Authorized private source readback for exact stock selected-face ownership, not fitting material."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;src=Path(sys.argv[1]);sys.path.insert(0,sys.argv[2]);from posed_glb import PosedGLB
g=PosedGLB(src);a=np.load(D/'private-truth/native-source.npz');P=a['target_P'];F=a['target_F']
def key(t):return tuple(sorted(tuple(np.rint(x/1e-9).astype('i8'))for x in t))
K={key(t)for t in P[F]};parts={p.name:p for p in g.parts()};out=[]
for n,k,nm,p in g.surfaces():
 if p['material']!=13:continue
 pt=parts[nm];idx=np.flatnonzero([key(t) in K for t in pt.points[pt.triangles]])
 out.append({'node':n,'mesh':g.doc['nodes'][n]['mesh'],'primitive':k,'name':nm,'face_indices':idx.tolist(),'raw_triangle_count':len(pt.triangles),'uint_index_sha':hashlib.sha256(pt.triangles.astype('<u4').tobytes()).hexdigest(),'raw_position_count':len(pt.points)})
assert sum(len(q['face_indices'])for q in out)==580
p=D/'private-truth/target-native-face-map.json';s=json.dumps(out,indent=2)+'\n';assert not p.exists()or p.read_text()==s;p.write_text(s)
