from pathlib import Path
import json,sys,hashlib
from collections import Counter
import numpy as np
D=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(D/'frozen-kit/base/qa'))
from posed_glb import PosedGLB
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
P8=D/'outer-order/willow-v8.glb';P7=D/'tip/willow-v7b.glb';P6=D/'sleeve/willow-v6b.glb'
m,n,b=PosedGLB(P8),PosedGLB(P7),PosedGLB(P6)
S='Willow hair v2 | Body flank | viewer-right outer S/0';H='Willow hair v2 | Cheek curl | viewer-right flared hook/0';names=lambda m:{o:p for _,_,o,p in m.surfaces()}
A,B,C=names(m),names(n),names(b);assert A.keys()==B.keys()==C.keys() and len(A)==82
assert m.nodes==n.nodes==b.nodes and m.doc['materials']==n.doc['materials']==b.doc['materials'] and m.doc['skins']==n.doc['skins']==b.doc['skins'] and m.doc['animations']==n.doc['animations']==b.doc['animations']
assert bytes(m.file.bin).startswith(bytes(n.file.bin)) and bytes(n.file.bin).startswith(bytes(b.file.bin))
T=0
for o,p in A.items():
 i=A[o]['indices'];assert np.array_equal(m.array(i),n.array(B[o]['indices']))and np.array_equal(m.array(i),b.array(C[o]['indices']))
 for k,v in p['attributes'].items():
  if o!=S or k not in ('POSITION','NORMAL'):assert np.array_equal(m.array(v),n.array(B[o]['attributes'][k])),(o,k,'v7')
  if o not in (H,S)or k not in ('POSITION','NORMAL'):assert np.array_equal(m.array(v),b.array(C[o]['attributes'][k])),(o,k,'v6')
 T+=len(m.triangles(o,p))
assert T==59960
def arr(x,p,k):return x.array(names(x)[p]['attributes'][k])
P0=arr(n,S,'POSITION');P=arr(m,S,'POSITION');F=m.triangles(S,A[S]);N0=arr(n,S,'NORMAL');N=arr(m,S,'NORMAL')
fx=np.ones(len(P),bool);fx[[j for i in [4,5,6] for j in range(i*8,(i+1)*8)]]=False
assert len(P)==274 and len(F)==544 and int((~fx).sum())==24
assert np.array_equal(P0[fx],P[fx])and np.array_equal(P[:,:2],P0[:,:2])and np.array_equal(N0[fx],N[fx])
R0=P0[:272].reshape(34,8,3);R=P[:272].reshape(34,8,3);err=float(np.max(np.abs((R-R[:,0:1])-(R0-R0[:,0:1])))*1000)
assert err<.0001
edge=Counter(tuple(sorted((int(a),int(b))))for f in F for a,b in zip(f,np.roll(f,-1)));direct=Counter((int(a),int(b))for f in F for a,b in zip(f,np.roll(f,-1)))
assert all(c==2 for c in edge.values())and all(direct[a,b]==direct[b,a]==1 for a,b in edge)
A2=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]);assert np.linalg.norm(A2,axis=1).min()>1e-12
vol=float(np.einsum('ij,ij->i',P[F[:,0]],np.cross(P[F[:,1]],P[F[:,2]])).sum()/6)
assert vol>0 and len(P)-len(edge)+len(F)==2
pcheck={}
for clip,t in [(None,0),('Willow_idle_turn_demo',1.),('Willow_idle_turn_demo',3.),('Shared hand flex diagnostic',.6)]:
 x={p.name:p for p in m.parts(clip=clip,time=t)};y={p.name:p for p in n.parts(clip=clip,time=t)};z={p.name:p for p in b.parts(clip=clip,time=t)}
 for o in x:
  if o!=S:assert np.array_equal(x[o].points,y[o].points)and np.array_equal(x[o].triangles,y[o].triangles)
  if o not in (S,H):assert np.array_equal(x[o].points,z[o].points)and np.array_equal(x[o].triangles,z[o].triangles)
 assert np.array_equal(x[S].points[fx],y[S].points[fx])
 pcheck[f'{clip or "rest"}@{t}']={'exact_81_parts_vs_V7b':True,'exact_80_parts_vs_V6b':True,'S_exact_fixed_native_positions':True}
r={'V8':sha(P8),'V7b':sha(P7),'V6b':sha(P6),'active_triangle_count':T,'active_parts':82,'S_vertices':len(P),'S_triangles':len(F),'S_moved_vertices':int((~fx).sum()),'S_fixed_vertices':int(fx.sum()),'S_primary_XY_exact':True,'actual_S_ring_vector_max_delta_mm_float32_rounding':err,'S_positive_outward_winding_closed_euler2':True,'S_volume_m3':vol,'S_zero_degenerate':True,'original_geometry_index_uv_skin_jw_material_anim_buffers_exact':True,'poseProof':pcheck}
(D/'outer-order/v8-native-proof.json').write_text(json.dumps(r,indent=2));print(r)
