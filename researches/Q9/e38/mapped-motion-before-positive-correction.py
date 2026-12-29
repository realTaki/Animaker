"""Exact source-only genuine Pilot native rotation transfer, no target future surface input."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
D=Path(__file__).resolve().parent;C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB,node_matrix
TARGET=Path('${ANIMAKE_PRIOR_STOCKING_STUDY}/private/source.glb');DRIVER=C/'dist/pilot/anime-pilot-quad.glb'
SOURCE='a9a81a5539e42c3116fb78ec4d587f5741ea64cf561faf4682e442ef22575c55';MOTION='debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede'
CLIPS=['Run_Loop','Guard','Walk_Loop','Idle_Glove']
SHA=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
CHILD={'Hips':'Spine','Spine':'Chest','Chest':'Neck','Neck':'Head'}
for s in ('L','R'):
 for a,b in [('UpperLeg','LowerLeg'),('LowerLeg','Foot'),('Foot','Toe'),('Shoulder','UpperArm'),('UpperArm','LowerArm'),('LowerArm','Hand'),('Hand','MiddleProximal')]:CHILD[a+'_'+s]=b+'_'+s
 for f in ('Thumb','Index','Middle','Ring','Little'):
  CHILD[f+'Proximal_'+s]=f+'Intermediate_'+s;CHILD[f+'Intermediate_'+s]=f+'Distal_'+s
def unit(x):
 z=np.linalg.norm(x);assert np.isfinite(z) and z>=1e-8;return x/z
def proper(M):
 U,s,V=np.linalg.svd(M[:3,:3]);R=U@V
 assert np.linalg.det(R)>0 and np.max(np.abs(R.T@R-np.eye(3)))<1e-8
 return R
def frame(k,sem,world):
 p=lambda n:world[sem[n]][:3,3]
 side=unit(p('Shoulder_L')-p('Shoulder_R'));up=unit(p('Neck')-p('Hips'));front=unit(np.cross(side,up));axis=unit(p(CHILD[k])-p(k))
 for v in (front,up,side):
  q=v-axis*(axis@v)
  if np.linalg.norm(q)>=1e-6:break
 y=unit(q);B=np.stack([axis,y,np.cross(axis,y)],1);assert np.linalg.det(B)>0
 return B
class Source:
 def __init__(self):
  assert SHA(TARGET)==SOURCE and SHA(DRIVER)==MOTION
  self.g=PosedGLB(TARGET);self.s=PosedGLB(DRIVER);self.mapping=json.loads((D/'actual-weight-support-census.json').read_text())['source_original_target_joint_mapping_candidate']
  self.semt={k:next(i for i,x in enumerate(self.g.nodes)if x.get('name')==k)for k in self.mapping};self.sems={k:next(i for i,x in enumerate(self.s.nodes)if x.get('name')==v)for k,v in self.mapping.items()}
  self.W=self.g.world();self.Ws=self.s.world();self.mapped={};self.names={}
  for k in CHILD:
   i=self.semt[k];j=self.sems[k];Bs=frame(k,self.sems,self.Ws);Bt=frame(k,self.semt,self.W)
   Cs=Bs.T@proper(self.Ws[j]);Ct=Bt.T@proper(self.W[i]);R0s=proper(node_matrix(self.s.nodes[j]));R0t=proper(node_matrix(self.g.nodes[i]));self.mapped[k]=(i,j,Cs,Ct,R0s,R0t)
  self.skin=self.g.doc['skins'][0];self.joints=self.skin['joints'];self.ib=self.g.array(self.skin['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1)
  active={v[0]for v in self.mapped.values()}
  owner={}
  for j in self.joints:
   k=j
   while k not in active and k in self.g.parent:k=self.g.parent[k]
   owner[j]=k if k in active else j
  self.groups=np.array([self.joints.index(owner[j])for j in self.joints]);self.names={i:self.g.nodes[j]['name']for i,j in enumerate(self.joints)}
 def drive(self,clip,t):
  source=self.s._at_time(clip,float(t));out={}
  for k,(i,j,Cs,Ct,R0s,R0t)in self.mapped.items():
   v=source.get((j,'rotation'))
   if v is None: # explicit unanimated source local baseline
    continue
   Q=Rotation.from_quat(v).as_matrix();delta=Cs@(R0s.T@Q)@Cs.T;R=R0t@Ct.T@delta@Ct
   assert np.linalg.det(R)>0 and np.max(np.abs(R.T@R-np.eye(3)))<1e-6
   out[(i,'rotation')]=Rotation.from_matrix(R).as_quat()
  return out
 def place(self,clip,t):return self.g.world(moved=self.drive(clip,t))
 def mat(self,clip,t):
  p=self.place(clip,t);return np.array([p[j]for j in self.joints])@self.ib
 def actual_owners(self):
  for i,k,n,p in self.g.surfaces():
   at=p['attributes'];N=sum(v.startswith('WEIGHTS_')for v in at);assert self.g.nodes[i]['skin']==0;J=np.hstack([self.g.array(at[f'JOINTS_{z}'])for z in range(N)]).astype(int);W=np.hstack([self.g.array(at[f'WEIGHTS_{z}'])for z in range(N)]);W/=W.sum(1,keepdims=True)
   yield n,i,p,J,W
def main():
 s=Source();need=set();rows={}
 for n,i,p,J,W in s.actual_owners():
  nz=W>1e-6;cnt=nz.sum(1);r=cnt>4;effective=np.array([len(set(s.groups[j]for j,z in zip(row,v)if z>0))for row,v in zip(J,W)])
  need.update(int(j)for j in np.unique(J[r][W[r]>0]));rows[n]={'native_raw_rows':len(W),'actual_positive_gt4':int(r.sum()),'max_effective_classes_on_gt4':int(effective[r].max())if r.any()else 0,'actual_gt4_classes_after_group':dict(__import__('collections').Counter(map(int,effective[r]))),'tiny_positive_le_1e-6_rows':int(((W>0)&(W<=1e-6)).any(1).sum())}
 # Include every positive raw source influence in 885 affected rows, not only strong.
 need=sorted(need);rep={s.names[i]:{'representative':s.names[int(s.groups[i])],'max_abs_matrix_difference':0.}for i in need}
 M=np.array([s.W[j]for j in s.joints])@s.ib
 def inspect(M):
  for j in need:
   v=float(abs(M[j]-M[s.groups[j]]).max());r=rep[s.names[j]];r['max_abs_matrix_difference']=max(v,r['max_abs_matrix_difference'])
 inspect(M);clipinfo={};rec=[]
 for c in CLIPS:
  ts=s.s.clip_keys(c);mx=0.;active=set()
  for t in ts:
   move=s.drive(c,float(t));active.update(s.g.nodes[i]['name']for i,k in move);M=s.mat(c,float(t));inspect(M)
   v=float(max(abs(M[j]-M[s.groups[j]]).max()for j in need));mx=max(mx,v)
  clipinfo[c]={'exact_source_key_count':len(ts),'source_duration_s':float(ts[-1]),'max_positive_helper_matrix_difference':mx,'actual_mapped_active_node_names':sorted(active)}
 out={'source_sha256':SOURCE,'actual_motion_sha256':MOTION,'target_handler':'Source original semantic PosedGLB native skeleton, rotation-only mapped actual source clip; all helpers fixed bind-local, no original target motion or root translation','target_actual_owner_rows':rows,'actual_all_positive_weight_support_bone_count':len(need),'actual_group_matrix_comparisons':rep,'max_actual_matrix_difference':max(v['max_abs_matrix_difference']for v in rep.values()),'all_four_clip_original_key_counts':clipinfo,'active_anatomical_mapping':{k:s.mapping[k]for k in s.mapped},'fixed_terminal_unmapped_source_names':sorted(set(s.mapping)-set(s.mapped)),'source_scope_no_candidate_or_held_geometry':True,'all_numeric_equivalent_1e_6':bool(all(v['max_abs_matrix_difference']<=1e-6 for v in rep.values())),'all_5plus_effective_at_most4':all(r['max_effective_classes_on_gt4']<=4 for r in rows.values())}
 (D/'actual-mapped-matrix-qualification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2),flush=True)
if __name__=='__main__':main()
