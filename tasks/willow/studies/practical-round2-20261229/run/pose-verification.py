from pathlib import Path
import json,sys,hashlib
import numpy as np
D=Path(__file__).resolve().parent.parent;R=Path(__import__('os').path.expandvars('${ANIMAKE_REPO}'));sys.path.insert(0,str(R/'base/qa'));from posed_glb import PosedGLB
O=PosedGLB(__import__('os').path.expandvars('${ANIMAKE_WILLOW_REAR_RETURN_WORK}/candidate.glb'));N=PosedGLB(D/'run/willow-r2-v3.glb')
clip=N.doc['animations'][0]['name'];joint=N.doc['skins'][0]['joints'][4];assert N.nodes[joint]['name']=='head_joint'
rest={p.name:p for p in N.parts(clip=clip,time=0)}
H={n:p for n,p in rest.items()if n.startswith('Willow hair v2 | ')}
for ni,k,n,p in N.surfaces():
 if n in H:
  J=N.array(p['attributes']['JOINTS_0']);W=N.array(p['attributes']['WEIGHTS_0']);assert np.all(J[:,0]==4)and np.all(W[:,0]==1)and np.all(W[:,1:]==0)
poses=[]
for t in [0.,.5,1.,1.5,2.,2.5,3.,3.5,4.]:
 P={p.name:p for p in N.parts(clip=clip,time=t)};B={p.name:p for p in O.parts(clip=clip,time=t)}
 common=[x for x in P if x not in H];assert len(common)==48
 assert all(np.array_equal(P[n].points,B[n].points)and np.array_equal(P[n].triangles,B[n].triangles)for n in common)
 head=N._at_time(clip,t).get((joint,'rotation'))
 moved=[float(np.linalg.norm(P[n].points-H[n].points,axis=1).max())for n in H]
 # Each native hair lock is rigid in the same head joint frame. Distances
 # between its neighboring surface vertices remain exact within glTF numeric tolerance.
 edgeerr=0.
 for n,q in H.items():
  F=q.triangles;A=q.points;B1=P[n].points
  a=np.linalg.norm(A[F[:,0]]-A[F[:,1]],axis=1);b=np.linalg.norm(B1[F[:,0]]-B1[F[:,1]],axis=1)
  edgeerr=max(edgeerr,float(np.max(abs(a-b))))
 poses.append(dict(time_seconds=t,head_rotation_quaternion=np.asarray(head).tolist(),moved_hair_parts=sum(x>1e-6 for x in moved),max_moved_m=max(moved),max_rigid_edge_length_error_m=edgeerr,retained_parts_exact=len(common)))
assert poses[2]['moved_hair_parts']==33 and poses[6]['moved_hair_parts']==33
out={'model_sha256':hashlib.sha256((D/'run/willow-r2-v3.glb').read_bytes()).hexdigest(),'clip':clip,'hair_weights':'all active new hair J0=4, W0=1, other weights 0; same native head_joint (no hair dynamic rig)','poses':poses,'scope':'Built-in actual idle head drive and native readback; no independent hair swing physics or swept contact PASS. Strict contacts checked rest,1s,3s separately.'}
(D/'run/pose-verification.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items()if k!='poses'},indent=2));print(poses[2],poses[6])
