"""Source-only native rigid material witness conditioning, no actual source true pivot read or solve."""
from pathlib import Path
import sys,json,hashlib,time
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
D=Path(__file__).resolve().parent;C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB
SRC=C/'dist/pilot/anime-pilot-quad.glb';SHA=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();OWNER='Legs/0';GROUPS=['pelvis','thigh_l']
TRAIN=[('Walk_Loop',.20),('Run_Loop',.42),('Jump_Land',.11)];SINGLE=2;HELD=[('Walk_Loop',.67),('Run_Loop',.12),('Jump_Land',.36),('Stroll_Loop',.35),('Jump_Start',.37)]
STEP=.0001
def rigid(P,Q):
    pm=P.mean(0);qm=Q.mean(0);A=(P-pm).T@(Q-qm);u,s,v=np.linalg.svd(A);R=v.T@np.diag([1,1,np.linalg.det(v.T@u.T)])@u.T;t=qm-R@pm
    assert np.linalg.det(R)>0
    residual=np.linalg.norm(P@R.T+t-Q,axis=1)
    return R,t,residual,np.linalg.svd(P-pm,compute_uv=False)
def fps(p,N):
    idx=[0];d=np.linalg.norm(p-p[0],axis=1)
    while len(idx)<N:
      i=int(np.argmax(d));assert i not in idx;idx.append(i);d=np.minimum(d,np.linalg.norm(p-p[i],axis=1))
    return np.asarray(idx)
def quant(x):return np.round(x/STEP)*STEP
def group_source():
    g=PosedGLB(SRC);assert SHA(SRC)=='debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede';i,k,n,p=next(x for x in g.surfaces()if x[2]==OWNER);at=p['attributes'];J=g.array(at['JOINTS_0']).astype(int);W=g.array(at['WEIGHTS_0']);skin=g.doc['skins'][g.nodes[i]['skin']];role=np.array([g.nodes[k]['name']for k in skin['joints']]);rest=g.parts(only=[OWNER])[0].points
    rows={};data={}
    for name in GROUPS:
      m=np.sum(np.where(role[J]==name,W,0),1)/W.sum(1)>=1-1e-12;idx=np.flatnonzero(m);Q,j=np.unique(rest[idx],axis=0,return_index=True);raw=idx[j[fps(Q,9)]];rows[name]={'pure_rows':len(idx),'pure_physical':len(Q),'roles':name,'selected_9_source_raw_rows':raw.tolist()};data[name]={'P':Q,'P9':rest[raw],'raw9':raw}
    return g,rows,data
def main():
    t0=time.monotonic();g,rows,data=group_source()
    # Common prior from nearest opposing pure-owner source surface groups only, no mixed weights or true joint matrix/pivot.
    P,Q=[data[k]['P']for k in GROUPS];d1,i1=cKDTree(Q).query(P);d2,i2=cKDTree(P).query(Q);D1=np.quantile(d1,.05);D2=np.quantile(d2,.05);m=np.vstack([(P[d1<=D1]+Q[i1[d1<=D1]])/2,(Q[d2<=D2]+P[i2[d2<=D2]])/2]);prior=m.mean(0)
    info=[];mat=[];native={}
    for idx,(c,ph) in enumerate(TRAIN):
       tm=float(ph*g.clip_length(c));pose=g.parts(only=[OWNER],clip=c,time=tm)[0].points
       stat={};obs=[]
       for num in [3,9]:
          pair=[]
          for name in GROUPS:
            rr=data[name]['raw9'][:num];p=data[name]['P9'][:num];q=quant(pose[rr]);R,t,err,s=rigid(p,q);_,_,rawerr,_=rigid(p,pose[rr])
            stat[name+f'_{num}']={'source_neutral_singular_mm':(s*1000).tolist(),'quantized_pose_rigid_RMS_mm':float(np.sqrt(np.mean(err*err))*1000),'quantized_pose_rigid_max_mm':float(err.max()*1000),'actual_unquantized_source_rigid_max_mm':float(rawerr.max()*1000)}
            pair.append((R,t))
          (R0,t0a),(R1,t1)=pair;R=R0.T@R1;t=R0.T@(t1-t0a);rv=Rotation.from_matrix(R).as_rotvec();angle=np.linalg.norm(rv);stat[f'relative_{num}']={'source_measured_rotation_deg':float(np.degrees(angle)),'source_measured_rotation_axis':(rv/angle).tolist(),'source_single_pivot_equation_singular':np.linalg.svd(np.eye(3)-R,compute_uv=False).tolist()}
          if num==3:mat.append(np.eye(3)-R)
       info.append({'clip':c,'phase':ph,'time':tm,'measurements':stat})
    S=np.linalg.svd(np.vstack(mat),compute_uv=False);print('stack',S,'condition',S[0]/S[-1],flush=True)
    for x in info:
        print(x['clip'],x['measurements']['relative_3'],[(k,v['source_neutral_singular_mm'],v['quantized_pose_rigid_max_mm'])for k,v in x['measurements'].items()if not k.startswith('relative')],flush=True)
    out={'scope':'actual source only from original native material 3D homologues with exact pure original source owner W oracle for marker selection; no true native pivot coordinate, no estimated pivot solved, no held states','source_sha256':SHA(SRC),'actual_native_marker_groups':rows,'common_source_geometry_prior_m':prior.tolist(),'prior_source_boundary_pair_count':len(m),'prior_source_boundary_distance_q05_mm':[float(D1*1000),float(D2*1000)],'actual_quantization_step_mm':STEP*1000,'A_single_strong_training_index':SINGLE,'actual_train_measurements':info,'actual_B_rank3_singular_values':S.tolist(),'actual_B_condition':float(S[0]/S[-1]),'held_source_roster_unread':HELD,'elapsed_s':time.monotonic()-t0}
    (D/'source-qualification.json').write_text(json.dumps(out,indent=2)+'\n')
    np.savez_compressed(D/'private-source-material-roster.npz',prior=prior,**{k+'_raw9':data[k]['raw9']for k in GROUPS},**{k+'_rest9':data[k]['P9']for k in GROUPS})
if __name__=='__main__':main()
