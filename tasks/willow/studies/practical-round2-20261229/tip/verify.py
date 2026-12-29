from pathlib import Path
import sys,json,hashlib
from collections import Counter
import numpy as np
D=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(D/'frozen-kit/base/qa'))
from posed_glb import PosedGLB
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
old=PosedGLB(D/'sleeve/willow-v6b.glb');n=PosedGLB(D/'tip/willow-v7b.glb')
name='Willow hair v2 | Cheek curl | viewer-right flared hook/0'
A={p:(i,k,q)for i,k,p,q in old.surfaces()};B={p:(i,k,q)for i,k,p,q in n.surfaces()};assert A.keys()==B.keys() and len(A)==82
assert old.nodes==n.nodes and old.doc['materials']==n.doc['materials']and old.doc['skins']==n.doc['skins']and old.doc['animations']==n.doc['animations']and old.doc['scenes']==n.doc['scenes']
assert bytes(n.file.bin).startswith(bytes(old.file.bin));allT=0
for p,(_,_,a)in A.items():
 b=B[p][2];F=old.triangles(p,a);assert np.array_equal(F,n.triangles(p,b));allT+=len(F)
 for k,v in a['attributes'].items():
  if p==name and k in ('POSITION','NORMAL'):continue
  assert np.array_equal(old.array(v),n.array(b['attributes'][k])),(p,k)
 assert a.get('material')==b.get('material')
assert allT==59960
a,b=A[name][2],B[name][2];P0=old.array(a['attributes']['POSITION']);P=n.array(b['attributes']['POSITION']);F=n.triangles(name,b)
fixed=np.r_[np.arange(48),96];assert np.array_equal(P0[fixed],P[fixed]);assert np.array_equal(old.array(a['attributes']['NORMAL'])[fixed],n.array(b['attributes']['NORMAL'])[fixed])
edge=Counter(tuple(sorted((int(a),int(b))))for f in F for a,b in zip(f,np.roll(f,-1)))
direct=Counter((int(a),int(b))for f in F for a,b in zip(f,np.roll(f,-1)))
assert all(c==2 for c in edge.values())and all(direct[a,b]==direct[b,a]==1 for a,b in edge)
d=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]);assert np.linalg.norm(d,axis=1).min()>1e-12
vol=np.einsum('ij,ij->i',P[F[:,0]],np.cross(P[F[:,1]],P[F[:,2]])).sum()/6
assert vol>0 and len(P)-len(edge)+len(F)==2
state={}
for clip,t in [(None,0),('Willow_idle_turn_demo',1.),('Willow_idle_turn_demo',3.),('Shared hand flex diagnostic',.6)]:
 x={p.name:p for p in old.parts(clip=clip,time=t)};y={p.name:p for p in n.parts(clip=clip,time=t)}
 for p in x:
  if p!=name:assert np.array_equal(x[p].points,y[p].points)and np.array_equal(x[p].triangles,y[p].triangles)
 assert np.array_equal(x[name].points[fixed],y[name].points[fixed])
 state[f'{clip or "rest"}@{t}']={'pose_unchanged_other_parts':81,'root_actual_position_exact':True}
r={'baseline_sha256':sha(D/'sleeve/willow-v6b.glb'),'candidate_sha256':sha(D/'tip/willow-v7b.glb'),'whole_triangles':allT,'whole_active_parts':len(A),'unchanged_other_parts':81,'unchanged_root_raw_vertices_and_normals':49,'selected_physical_vertices':len(P),'selected_triangles':len(F),'selected_closed_positive_outward_winding':True,'volume_m3':float(vol),'minDoubleTriangleAreaM2':float(np.linalg.norm(d,axis=1).min()),'unchanged_glb_binary_prefix_skin_material_animation_I_UV_JW':True,'poseProof':state,'admitted':False}
(D/'tip/v7b-native-proof.json').write_text(json.dumps(r,indent=2));print(r)
