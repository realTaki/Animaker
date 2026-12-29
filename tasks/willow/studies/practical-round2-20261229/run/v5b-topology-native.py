from pathlib import Path
import json,hashlib,sys
from collections import Counter
import numpy as np
D=Path(__file__).resolve().parent.parent;R=D/'frozen-kit';sys.path.insert(0,str(R/'base/qa'))
from posed_glb import PosedGLB
m=PosedGLB(D/'run/willow-r2-v5b.glb');wanted=json.loads((D/'run/new-hair-meshes-v5b.json').read_text());q={p['name']:p for p in wanted};rows=[]
for ni,k,n,p in m.surfaces():
 if not n.startswith('Willow hair v2 | '):continue
 x=n.removeprefix('Willow hair v2 | ').removesuffix('/0');s=q[x]
 P=m.array(p['attributes']['POSITION']);F=m.array(p['indices']).astype(int).reshape(-1,3)
 assert np.array_equal(P,np.asarray(s['positions'],dtype='f4').astype(float)) and np.array_equal(F,np.asarray(s['indices'],int))
 E=Counter(tuple(sorted((a,b)))for f in F for a,b in zip(f,np.roll(f,-1)))
 C=Counter((a,b)for f in F for a,b in zip(f,np.roll(f,-1)))
 v6=np.einsum('ij,ij->i',P[F[:,0]],np.cross(P[F[:,1]],P[F[:,2]])).sum()
 area=np.linalg.norm(np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]),axis=1)
 rows.append(dict(name=x,triangles=len(F),triangle_degenerates=int((area<=1e-16).sum()),edges_bad=sum(c!=2 for c in E.values()),bad_opposite_winding=sum(C[a,b]!=1 or C[b,a]!=1 for a,b in E),signed_volume_m3=float(v6/6),euler=len(P)-len(E)+len(F)))
assert len(rows)==34
out={'candidate_sha256':hashlib.sha256((D/'run/willow-r2-v5b.glb').read_bytes()).hexdigest(),'actual_raw_native_P_F_equal_measured_mesh':True,'mesh_count':len(rows),'triangles':sum(q['triangles']for q in rows),'degenerate_total':sum(q['triangle_degenerates']for q in rows),'bad_edges':sum(q['edges_bad']for q in rows),'bad_winding':sum(q['bad_opposite_winding']for q in rows),'positive_volumes':sum(q['signed_volume_m3']>0 for q in rows),'euler2':sum(q['euler']==2 for q in rows),'rows':rows}
assert out['degenerate_total']==out['bad_edges']==out['bad_winding']==0 and out['positive_volumes']==out['euler2']==34
(D/'run/v5b-topology-native.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items()if k!='rows'},indent=2))
