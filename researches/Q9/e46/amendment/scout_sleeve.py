"""Source-only alternate sleeve: exact rest, authored skeleton transform variation, rank census. No source W retrieval in rank."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from scipy.spatial.transform import Rotation
D=Path(__file__).resolve().parent;C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB
from render_views import Camera
SRC=C/'dist/willow/willow-wardrobe.glb';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();m=PosedGLB(SRC);node,_,name,pr=next(x for x in m.surfaces()if x[2]=='Bishop sleeve r/0');at=pr['attributes'];P0=m.array(at['POSITION']);I0=m.triangles(name,pr);P,ix,inv=np.unique(P0,axis=0,return_index=True,return_inverse=True);I=inv[I0]
skin=m.doc['skins'][m.nodes[node]['skin']];jn=skin['joints'];by={m.nodes[k]['name']:i for i,k in enumerate(jn)}
labs=['upperarm_r','lowerarm_r','hand_r','sleeve_upperarm_r_0','sleeve_lowerarm_r_0'];owners=np.array([by[n]for n in labs]);ib=m.array(skin['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1);bind=np.linalg.inv(ib)
# Actual source region geometric bounds with source bone segments, no target interior W filtering.
elbow=bind[owners[1],:3,3];shoulder=bind[owners[0],:3,3];wrist=bind[owners[2],:3,3];u=(wrist-shoulder);u/=np.linalg.norm(u);z=(P-elbow)@u;radius=np.linalg.norm(P-elbow-z[:,None]*u,axis=1)
print(node,name,len(P0),len(P),len(I),len(labs),'axial extent',z.min(),z.max(), 'median radius',np.median(radius))
roi=np.flatnonzero((abs(z)<=.12))
print('actual geometry-selected 120mm elbow band',len(roi),'rho range',radius[roi].min(),radius[roi].max())
cn='Cloth turn and rest';L=m.clip_length(cn);phases=[.34,.4,.46];angles=[-105,-90,-75]
def skinmat(f):
 ws=m.world(moved=m._at_time(cn,L*f));return np.array([ws[jn[k]]for k in owners])@ib[owners]
K={f:skinmat(f)for f in phases}
# Data-only columns mapping source-known rest material coords as a function of joint transforms.
# Subtract final coefficient due sum W=1; no observed source target yet.
Dpts={f:np.einsum('jab,vb->vja',K[f][:,:3,:3],P)+K[f][:,None,:3,3].transpose(1,0,2)for f in phases}
def rank_for(fs):
 rows=[]
 for f,y in zip(fs,angles):
  cam=Camera((0,0,0),.60,y,pitch=0,size=(640,640))
  Cproj=np.array([cam.axes[0],-cam.axes[1]])*(640/.60)
  XY=Dpts[f]@Cproj.T;rows.append((XY[:,:-1]-XY[:,-1:]).transpose(0,2,1))
 G=np.concatenate(rows,axis=1)
 ss=np.linalg.svd(G,compute_uv=False);rank=np.sum(ss>1e-7,axis=1);condition=np.divide(ss[:,0],ss[:,-1],out=np.full(len(P),np.inf),where=ss[:,-1]>1e-7)
 return G,ss,rank,condition
A=rank_for([.4,.4,.4]);B=rank_for(phases)
print('A/B rank histogram',np.bincount(A[2][roi],minlength=5),np.bincount(B[2][roi],minlength=5));print('B full rank min sigma and median',np.quantile(B[1][roi,-1],[0,.1,.5,.9,1]))
# Separate source pose transform and source W support census ONLY after data-only rank.
J=m.array(at['JOINTS_0']).astype(int);W=m.array(at['WEIGHTS_0'])
J0=J[ix];W0=W[ix]
print('source author evaluator support',[(m.nodes[jn[k]]['name'],int(np.sum((J0[roi]==k)&(W0[roi]>0))))for k in np.unique(J0[roi][W0[roi]>0])])
print('helper relative dynamic:',{f:float(np.max(abs(K[f][3]-K[f][0])))for f in phases})
out={'source_sha256':sha(SRC),'source_native_part':f'{node}:{name}','source_rawV':len(P0),'source_exact_physicalV':len(P),'source_T':len(I),'actual_fixed_geometry_roi_V':len(roi),'actual_axis_min_max_mm':[float(z.min()*1000),float(z.max()*1000)],'actual_owner_roster':labs,'actual_source_real_motion':cn,'actual_source_pose_phases':phases,'actual_source_camera_yaws':angles,'matrix_scope':'data-only original bind points plus original joint transforms, exact sum=1 difference matrix 6x4; no author target W/poses used in matrix rank','A_same_time_rank_histogram':np.bincount(A[2][roi],minlength=5).tolist(),'B_varied_time_rank_histogram':np.bincount(B[2][roi],minlength=5).tolist(),'B_smallest_singular_value_roi_quantiles_px_per_weight':np.quantile(B[1][roi,-1],[0,.1,.5,.9,1]).tolist(),'B_condition_roi_quantiles':np.quantile(B[3][roi],[0,.1,.5,.9,1]).tolist(),'rank_only_not_fit':True,'source_original_W_evaluator_support_roi':[(m.nodes[jn[k]]['name'],int(np.sum((J0[roi]==k)&(W0[roi]>0))))for k in np.unique(J0[roi][W0[roi]>0])]}
(D/'sleeve-source-rank-scout.json').write_text(json.dumps(out,indent=2)+'\n')
np.savez_compressed(D/'private-sleeve-source-geom.npz',P=P,I=I,ix=ix,inv=inv,roi=roi,owners=owners,axis=z,actual_skeleton_A_matrix=A[0],actual_skeleton_B_matrix=B[0],actual_A_singular=A[1],actual_B_singular=B[1])
print(out)
