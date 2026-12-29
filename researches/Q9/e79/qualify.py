"""Source-only actual native known 4-bone local domain and inverse matrix conditioning; no weight estimator run."""
from pathlib import Path
import sys,json,hashlib,time
import numpy as np
D=Path(__file__).resolve().parent;C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB
from scipy.linalg import null_space
SRC=C/'dist/pilot/anime-pilot-quad.glb';SHA=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();OWNER='Torso/0';BONES=['spine_03','neck_01','clavicle_l','upperarm_l'];TRAIN=[('Idle_Glove',.28),('Idle_Look',.36),('Helm_Left',.31)];HELD=[('Idle_Glove',.61),('Idle_Look',.64),('Helm_Right',.58),('Jump_Start',.23),('Stroll_Loop',.42)]
STEP=.0001;N=null_space(np.ones((1,4)));assert N.shape==(4,3)
def source():
 g=PosedGLB(SRC);assert SHA(SRC)=='debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede';i,k,n,p=next(x for x in g.surfaces()if x[2]==OWNER);at=p['attributes'];skin=g.doc['skins'][g.nodes[i]['skin']];names=[g.nodes[j]['name']for j in skin['joints']];J=g.array(at['JOINTS_0']).astype(int);W=g.array(at['WEIGHTS_0']);W0=np.zeros((len(J),len(names)))
 for k in range(J.shape[1]):np.add.at(W0,(np.arange(len(J)),J[:,k]),W[:,k])
 W0/=W0.sum(1,keepdims=True);ids=np.array([names.index(k)for k in BONES]);pos=g.array(at['POSITION']);F=g.triangles(OWNER,p);rest=g.parts(only=[OWNER])[0].points;P=np.hstack([pos,np.ones((len(pos),1))])
 keys=np.hstack([pos,W0]+[g.array(x['POSITION'])for x in p.get('targets',[])if 'POSITION'in x]);_,first,ix=np.unique(keys,axis=0,return_index=True,return_inverse=True)
 region=(rest[:,0]>.03)&(rest[:,0]<.27)&(rest[:,1]>1.15)&(rest[:,1]<1.46)
 selected=region&(W0[:,ids]>0).all(1)&(W0[:,ids].sum(1)>=1-1e-12)&((W0>0).sum(1)==4)
 group=np.unique(ix[selected]);raw=np.isin(ix,group);rep=first[group];assert selected[rep].all() and raw.sum()>=len(rep)
 # Every geometric duplicate of affected bind P must belong to same selected group and known source effective weights; otherwise unsupported preserve/abstain.
 _,pfirst,pix=np.unique(pos,axis=0,return_index=True,return_inverse=True);bad=np.unique(pix[raw]&np.iinfo(np.int64).max)
 selP=np.unique(pix[raw]);conflict=np.unique(pix[~raw]);badP=np.intersect1d(selP,conflict);good=~np.isin(pix[rep],badP)
 group=group[good];rep=first[group];raw=np.isin(ix,group)
 return g,i,p,at,skin,names,J,W,W0,ids,pos,F,first,ix,group,rep,raw,len(badP)
def matrices(g,skin,ids,c,ph):
 w=g.world(moved=g._at_time(c,ph*g.clip_length(c)));ib=g.array(skin['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1)
 return np.asarray([w[skin['joints'][i]]for i in ids])@ib[ids]
def design(M,P):
 # [pose, group, 4, 4] known true source joint matrices + neutral source points.
 Q=np.einsum('tgij,nj->tngi',M,P)[...,:3];return Q.transpose(1,0,3,2).reshape(len(P),-1,4)
def main():
 t=time.monotonic();g,i,p,at,skin,names,J,W,W0,ids,P,F,first,ix,gr,rep,raw,conf=source()
 M=np.stack([matrices(g,skin,ids,c,f)for c,f in TRAIN]);A=design(M,np.c_[P[rep],np.ones(len(rep))]);S=np.linalg.svd(A@N,compute_uv=False);condition=S[:,0]/np.maximum(S[:,-1],1e-15);true=W0[rep][:,ids];mn=true.min(1)
 # Fixed source feasible qualifier: fully rank3 sigma_min≥.0002m and κ≤1000, preserve all other rows. No observed weight estimates.
 ok=(S[:,-1]>=.0002)&(condition<=1000);goodgr=gr[ok];goodrep=first[goodgr];goodraw=np.isin(ix,goodgr)
 # Direct actual source observed P matches source known linear design at source original hidden W as custody diagnostic only.
 err=[]
 for j,(c,f)in enumerate(TRAIN):
    q=g.parts(only=[OWNER],clip=c,time=f*g.clip_length(c))[0].points[rep];pred=np.einsum('nki,ni->nk',A[:,j*3:j*3+3,:],true);err.append(float(np.max(np.linalg.norm(q-pred,axis=1))*1000))
 out={'scope':'actual source local native 4-positive bone support oracle for selection, no true source W values used by future weight fitter; source-only rank, source hidden W boundary metadata and true source direct native transformation parity; no weight solve or held states','source_sha256':SHA(SRC),'actual_source_bone_names':BONES,'actual_original_oracle_support_physical_rows':len(rep),'actual_source_duplicate_geometry_conflicts_excluded':conf,'actual_qualified_physical_rows':int(ok.sum()),'actual_qualified_raw_rows':int(goodraw.sum()),'source_all_original_raw_owner_rows':len(P),'source_all_original_faces':len(F),'actual_source_affected_faces':int(goodraw[F].any(1).sum()),'train_native_poses':TRAIN,'held_native_poses_unread':HELD,'actual_source_sigma_min_m_quantiles':np.quantile(S[:,-1],[0,.1,.5,.9,1]).tolist(),'actual_source_condition_quantiles':np.quantile(condition,[0,.1,.5,.9,1]).tolist(),'true_hidden_weight_min_qualifying_quantiles_metadata':np.quantile(mn[ok],[0,.1,.5,.9,1]).tolist()if ok.any()else [],'actual_qualified_rows_min_hidden_source_weight_le_005':int((mn[ok]<=.005).sum()),'actual_qualified_rows_min_hidden_source_weight_le_01':int((mn[ok]<=.01).sum()),'actual_qualified_sigma_min_le_005m':int((S[ok,-1]<=.005).sum()),'actual_true_native_pose_design_custody_max_mm':max(err),'source_condition_gate':{'minimum_sigma_m':.0002,'max_condition':1000},'elapsed_s':time.monotonic()-t}
 (D/'source-qualification.json').write_text(json.dumps(out,indent=2)+'\n');np.savez_compressed(D/'private-source-domain.npz',group=goodgr,rep=goodrep,first=first,ix=ix,selected=goodraw,I=ix[F],F=F,ids=ids)
 print(json.dumps(out,indent=2))
if __name__=='__main__':main()
