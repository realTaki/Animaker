"""Private actual source loader and fixed anatomical pose transfer. Not imported by fitter."""
from pathlib import Path
import json,math
import numpy as np
from scipy.spatial.transform import Rotation
from common import C,sha,coords,unit,dump
import inspect_vrm
from inspect_vrm import read_glb,accessor
assert sha(inspect_vrm.__file__)==C['vrm_reader_sha256']
MAP={
 'hips':'pelvis','spine':'spine_01','chest':'spine_02','upperChest':'spine_03','neck':'neck_01','head':'Head',
}
for L,s in [('left','l'),('right','r')]:
 for a,b in [('Shoulder','clavicle'),('UpperArm','upperarm'),('LowerArm','lowerarm'),('Hand','hand'),('UpperLeg','thigh'),('LowerLeg','calf'),('Foot','foot'),('MiddleProximal','middle_01'),('Toes','ball')]:
  MAP[L+a]=b+'_'+s
CHILD={'hips':'spine','spine':'chest','chest':'upperChest','upperChest':'neck','neck':'head'}
for L in ['left','right']:
 for a,b in [('Shoulder','UpperArm'),('UpperArm','LowerArm'),('LowerArm','Hand'),('Hand','MiddleProximal'),('UpperLeg','LowerLeg'),('LowerLeg','Foot'),('Foot','Toes')]:
  CHILD[L+a]=L+b
# Head is an unmapped endpoint in these transferred rotations; the original native rest rotation is kept.
PARENTS={'hips':None,'spine':'hips','chest':'spine','upperChest':'chest','neck':'upperChest','head':'neck'}
for L in ['left','right']:
 for a,b in [('Shoulder','upperChest'),('UpperArm','Shoulder'),('LowerArm','UpperArm'),('Hand','LowerArm'),('UpperLeg','hips'),('LowerLeg','UpperLeg'),('Foot','LowerLeg')]:
  PARENTS[L+a]=L+b if b not in ['hips','upperChest'] else b

def local(n,rot=None):
 if 'matrix'in n:
  assert rot is None
  return np.array(n['matrix'],float).reshape(4,4,order='F')
 x=np.eye(4);x[:3,:3]=(Rotation.from_quat(n.get('rotation',[0,0,0,1])).as_matrix() if rot is None else rot)@np.diag(n.get('scale',[1,1,1]));x[:3,3]=n.get('translation',[0,0,0]);return x
def world(g,rots=None):
 rots=rots or {};parents={c:i for i,n in enumerate(g['nodes']) for c in n.get('children',[])};cache={}
 def calc(i):
  if i not in cache:
   v=local(g['nodes'][i],rots.get(i));cache[i]=(calc(parents[i])@v if i in parents else v)
  return cache[i]
 return np.stack([calc(i) for i in range(len(g['nodes']))])
def proper(M):
 # Extract rotation only; never transport original source scale.
 U,s,V=np.linalg.svd(M[:3,:3]);R=U@V
 assert np.linalg.det(R)>0 and np.max(np.abs(R.T@R-np.eye(3)))<=1e-8
 return R
def basis(name,m,W):
 p=lambda n:W[m[n],:3,3]
 side=unit(p('leftShoulder')-p('rightShoulder'));up=unit(p('neck')-p('hips'));front=unit(np.cross(side,up))
 assert np.linalg.norm(front)>.999
 u=unit(p(CHILD[name])-p(name));assert np.linalg.norm(u)>.999
 for v in (front,up,side):
  y=v-u*(v@u)
  if np.linalg.norm(y)>=1e-6:break
 v=unit(y);B=np.column_stack([u,v,np.cross(u,v)]);assert np.linalg.det(B)>0 and np.max(np.abs(B.T@B-np.eye(3)))<=1e-8
 return B
def source_assets(source,motion):
 assert sha(source)==C['source_sha256'] and sha(motion)==C['motion_sha256']
 g,b=read_glb(source);h,d=read_glb(motion);sem={x['bone']:x['node'] for x in g['extensions']['VRM']['humanoid']['humanBones']}
 names={n.get('name'):i for i,n in enumerate(h['nodes'])}
 semS={k:names[v]for k,v in MAP.items()}
 W=world(g);WS=world(h)
 A=np.array([W[sem[k],:3,3] for k in ('hips','neck','leftFoot','rightFoot')]);converted=A.copy();converted[:,[0,2]]*=-1
 O=converted[0].copy();O[1]=(converted[1,1]+.5*(converted[2,1]+converted[3,1]))/2
 frame={'origin_canonical_m':O.tolist(),'proper_y180':True}
 Akeys=set(C['candidate_rig_names'])|{'leftMiddleProximal','rightMiddleProximal','leftToes','rightToes'}
 anchors={k:coords(frame,W[sem[k],:3,3]).tolist() for k in sorted(Akeys)}
 # Native represented exact core skin primitive. No source geometry in train/rig.json.
 n=g['nodes'][C['target_source_node']];p=g['meshes'][n['mesh']]['primitives'][C['target_source_primitive']]
 assert g['materials'][p['material']]['name']=='N00_000_00_Body_00_SKIN'
 P0=accessor(g,b,p['attributes']['POSITION']).astype(float);F=accessor(g,b,p['indices']).reshape(-1,3).astype(np.int32)
 used=np.unique(F);remap=np.full(len(P0),-1);remap[used]=np.arange(len(used));P=P0[used];F=remap[F].astype(np.int32);assert (len(P),len(F))==(3295,5970)
 skin=g['skins'][n['skin']];joints=np.array(skin['joints']);ib=accessor(g,b,skin['inverseBindMatrices']).astype(float).reshape(-1,4,4).transpose(0,2,1)
 J=accessor(g,b,p['attributes']['JOINTS_0'])[used].astype(int);Wgt=accessor(g,b,p['attributes']['WEIGHTS_0'])[used].astype(float)
 assert Wgt.min()>=0 and np.max(abs(Wgt.sum(1)-1))<1e-6
 return dict(g=g,h=h,b=b,d=d,sem=sem,semS=semS,W=W,WS=WS,frame=frame,anchors=anchors,F=F,P=P,skinJ=joints,ib=ib,J=J,weights=Wgt)

def actual_pose(a,rot):
 M=world(a['g'],rot)[a['skinJ']]@a['ib'];ww=a['weights']/a['weights'].sum(1,keepdims=True)
 p=np.einsum('vjab,vb,vj->va',M[a['J']],np.c_[a['P'],np.ones(len(a['P']))],ww)[:,:3]
 assert np.isfinite(p).all()
 return coords(a['frame'],p),a['F']

def target_transforms(a):
 # All six predetermined frames. This routine receives known rest rig and source native rotation tracks only.
 g,h,sem,ss=a['g'],a['h'],a['sem'],a['semS'];W,WS=a['W'],a['WS'];orig=a['frame']['origin_canonical_m'];Y=np.diag([-1.,1.,-1.,1.]);K=Y.copy();K[:3,:3]*=1000;K[:3,3]=-np.array(orig)*1000;Ki=np.linalg.inv(K)
 out=[];basis_receipt={}
 for k in C['candidate_rig_names']:
  if k not in CHILD:continue
  Bs=basis(k,ss,WS);Bt=basis(k,sem,W);Cs=Bs.T@proper(WS[ss[k]]);Ct=Bt.T@proper(W[sem[k]])
  basis_receipt[k]={'source_node':ss[k],'target_node':sem[k],'source_anatomical_world_basis':Bs.tolist(),'target_anatomical_world_basis':Bt.tolist(),'source_local_to_anatomical':Cs.tolist(),'target_local_to_anatomical':Ct.tolist()}
 for action,ids in C['motion_keys'].items():
  clip=next(x for x in h['animations']if x['name']==action);chs={q['target']['node']:clip['samplers'][q['sampler']]for q in clip['channels']if q['target']['path']=='rotation'}
  # All chosen mapped tracks native same key roster (excluding head, which remains rest relative to neck).
  keys={k:accessor(h,a['d'],chs[ss[k]]['input'])for k in C['candidate_rig_names'] if k in CHILD}
  assert all(np.array_equal(next(iter(keys.values())),v)for v in keys.values())
  for i in ids:
   rot={}
   for k in keys:
    si,ti=ss[k],sem[k];s=chs[si];assert s.get('interpolation','LINEAR')=='LINEAR';q=accessor(h,a['d'],s['output'])[i].astype(float);assert np.isfinite(q).all()
    Rs0=proper(local(h['nodes'][si]));Rst=Rotation.from_quat(q).as_matrix();Rt0=proper(local(g['nodes'][ti]))
    Cs=basis(k,ss,WS).T@proper(WS[si]);Ct=basis(k,sem,W).T@proper(W[ti])
    delta=Cs@(Rs0.T@Rst)@Cs.T;RR=Rt0@Ct.T@delta@Ct
    assert np.linalg.det(RR)>0 and np.max(np.abs(RR.T@RR-np.eye(3)))<=1e-8
    rot[ti]=RR
   wt=world(g,rot);M=np.stack([K@wt[sem[k]]@np.linalg.inv(W[sem[k]])@Ki for k in C['candidate_rig_names']])
   out.append({'action':action,'key':i,'time':float(next(iter(keys.values()))[i]),'target_local_rotations':{str(k):v.tolist()for k,v in rot.items()},'candidate_skin_transforms':M.tolist()})
 return {'scope':'Private exact Pilot native key rotations mapped to known VRoid anatomy; no source mesh evaluated during mapping. Target/source/candidate share transforms. No original donor motion clip.','frame':a['frame'],'parents':PARENTS,'anchors':a['anchors'],'basis_private_receipt':basis_receipt,'poses':out}
