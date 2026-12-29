from pathlib import Path
import json,sys,hashlib
from collections import Counter
import numpy as np
D=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(D/'frozen-kit/base/qa'))
from posed_glb import PosedGLB
from strict_crossing_gate import cross_exact
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
P9=D/'crescent/willow-v9.glb';P8=D/'outer-order/willow-v8.glb';old=PosedGLB(P8);new=PosedGLB(P9)
H='Willow hair v2 | Cheek curl | viewer-right flared hook/0'
A={o:p for _,_,o,p in old.surfaces()};B={o:p for _,_,o,p in new.surfaces()};assert A.keys()==B.keys()and len(A)==82
assert old.nodes==new.nodes and old.doc['skins']==new.doc['skins'] and old.doc['materials']==new.doc['materials']and old.doc['animations']==new.doc['animations']and old.doc['scenes']==new.doc['scenes']
assert bytes(new.file.bin).startswith(bytes(old.file.bin))
T=0
for n,p in A.items():
 q=B[n];assert np.array_equal(old.triangles(n,p),new.triangles(n,q));T+=len(old.triangles(n,p))
 for k,v in p['attributes'].items():
  if n==H and k in ('POSITION','NORMAL'):continue
  assert np.array_equal(old.array(v),new.array(q['attributes'][k])),(n,k)
 assert p.get('material')==q.get('material')
assert T==59960
P0=old.array(A[H]['attributes']['POSITION']);P=new.array(B[H]['attributes']['POSITION']);N0=old.array(A[H]['attributes']['NORMAL']);N=new.array(B[H]['attributes']['NORMAL']);F=old.triangles(H,A[H])
assert P.shape==(98,3)and F.shape==(192,3)
fixed=np.ones(98,bool)
for i in range(6,11):
 for j in (0,1,3,4,5,7):fixed[8*i+j]=False
assert np.array_equal(P0[fixed],P[fixed])and np.array_equal(N0[fixed],N[fixed])
r0=P0[:96].reshape(12,8,3);r=P[:96].reshape(12,8,3)
assert np.array_equal(r[:,2],r0[:,2])and np.array_equal(r[:,6],r0[:,6])and np.array_equal(r[-1],r0[-1])and np.array_equal(P[-2:],P0[-2:])
err=float(np.max(np.abs((r0[:,[1,2,3],:]-r0[:,[7,6,5],:])-(r[:,[1,2,3],:]-r[:,[7,6,5],:])))*1000)
assert err<.0001
edge=Counter(tuple(sorted((int(a),int(b))))for f in F for a,b in zip(f,np.roll(f,-1)));dr=Counter((int(a),int(b))for f in F for a,b in zip(f,np.roll(f,-1)))
assert all(c==2 for c in edge.values())and all(dr[a,b]==dr[b,a]==1 for a,b in edge)
d=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]);assert np.linalg.norm(d,axis=1).min()>1e-12
v=float(np.einsum('ij,ij->i',P[F[:,0]],np.cross(P[F[:,1]],P[F[:,2]])).sum()/6);assert v>0 and len(P)-len(edge)+len(F)==2
proof={}
for clip,t in [(None,0),('Willow_idle_turn_demo',1.),('Willow_idle_turn_demo',3.),('Shared hand flex diagnostic',.6)]:
 x={p.name:p for p in old.parts(clip=clip,time=t)};y={p.name:p for p in new.parts(clip=clip,time=t)}
 for n in x:
  if n!=H:assert np.array_equal(x[n].points,y[n].points)and np.array_equal(x[n].triangles,y[n].triangles)
 assert np.array_equal(x[H].points[fixed],y[H].points[fixed])
 proof[f'{clip or "rest"}@{t}']={'unchanged_other81':True,'root_fixed_actual':True,'guide_and_back_actual_pose_exact':True}
# New vs old exact local face-pair ids are not hidden by count differences.
x={p.name:p for p in old.parts()};y={p.name:p for p in new.parts()};groups=[]
for name in ['Willow hair v2 | Body flank | viewer-right outer S/0','Willow hair v2 | Left crown | upper side swept ribbon/0']:
 a=x[H];b=x[name];c=y[H];g=y[name];oldp=set(tuple(map(int,p))for p in cross_exact(a.points,a.triangles,b.points,b.triangles));newp=set(tuple(map(int,p))for p in cross_exact(c.points,c.triangles,g.points,g.triangles))
 def yr(p,q):return float((p.points[p.triangles[q[0]]].mean(0)[1]+g.points[g.triangles[q[1]]].mean(0)[1])/2)
 added=newp-oldp
 groups.append({'owner':name,'old_count':len(oldp),'new_count':len(newp),'same_pair_count':len(oldp&newp),'old_removed':len(oldp-newp),'new_pair_ids_count':len(added),'new_pair_actual_centroid_y_min_m':min([yr(c,q)for q in added],default=None),'new_pair_actual_centroid_y_max_m':max([yr(c,q)for q in added],default=None)})
r={'V9':sha(P9),'V8':sha(P8),'active_triangles':T,'active_parts':82,'hook_vertices':len(P),'hook_faces':len(F),'changed_vertices':int((~fixed).sum()),'exact_fixed_vertices':int(fixed.sum()),'fixed_guide_back_root_tip_caps_exact':True,'actual_paired_section_thickness_vector_error_mm_float32':err,'closed_positive_volume_euler2':True,'volume_m3':v,'zero_degenerate':True,'whole_parent_buffer_and_81_other_raw_geometry_skin_material_I_UV_JW_animations_exact':True,'poseProof':proof,'same_index_intersection_pair_delta':groups}
(D/'crescent/v9-native-proof.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
