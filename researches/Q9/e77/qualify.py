"""Source-only native material owner discovery qualification, true source W evaluation metadata only."""
from pathlib import Path
import sys,json,hashlib,time
import numpy as np
D=Path(__file__).resolve().parent;C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB
SRC=C/'dist/pilot/anime-pilot-quad.glb';SHA=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();OWNER='Legs/0'
TRAIN=[('Walk_Loop',.33),('Run_Loop',.56),('Jump_Start',.22)];HELD=[('Walk_Loop',.14),('Run_Loop',.77),('Jump_Land',.49)];STEP=.0001;N=512
def fps(p,N):
 idx=[0];d=np.linalg.norm(p-p[0],axis=1)
 while len(idx)<N:
    i=int(np.argmax(d));assert i not in idx;idx.append(i);d=np.minimum(d,np.linalg.norm(p-p[i],axis=1))
 return np.asarray(idx)
def quant(p):return np.round(p/STEP)*STEP
def rigid(P,Q):
 p=P.mean(0);q=Q.mean(0);u,_,v=np.linalg.svd((P-p).T@(Q-q));R=v.T@np.diag([1,1,np.linalg.det(v.T@u.T)])@u.T;return R,q-R@p
def labels_source(g,rows):
 i,k,n,p=next(x for x in g.surfaces()if x[2]==OWNER);a=p['attributes'];j=g.array(a['JOINTS_0'])[rows].astype(int);w=g.array(a['WEIGHTS_0'])[rows];names=np.array([g.nodes[j]['name']for j in g.doc['skins'][g.nodes[i]['skin']]['joints']]);w=w/w.sum(1,keepdims=True)
 p=np.sum(np.where(names[j]=='pelvis',w,0),1);t=np.sum(np.where(names[j]=='thigh_l',w,0),1);oth=1-p-t
 pure=np.where(p>=1-1e-12,0,np.where(t>=1-1e-12,1,-1))
 strong=(pure<0)&(((p>=.15)&(t>=.15))|(oth>=.15));return pure,strong,np.c_[p,t,oth]
def main():
 t0=time.monotonic();g=PosedGLB(SRC);assert SHA(SRC)=='debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede';P=g.parts(only=[OWNER])[0].points
 # Geometry-only fixed neutral anatomical region, no W, joint metadata or posed labels involved in selection.
 idx=np.flatnonzero((P[:,0]>=.005)&(P[:,1]>=.63)&(P[:,1]<=1.04));p,i=np.unique(P[idx],axis=0,return_index=True);sel=fps(p,N);rows=idx[i[sel]];P=p[sel]
 dev=np.arange(0,N,2);held=np.arange(1,N,2);labs,strong,w=labels_source(g,rows)
 # True source owner census eligibility only for both fixed material strata; no actual held posed geometry.
 def census(i):
  return {'count':len(i),'actual_true_pure_pelvis':int((labs[i]==0).sum()),'actual_true_pure_thigh':int((labs[i]==1).sum()),'actual_true_strong_mixed_or_other':int(strong[i].sum()),'actual_other_near_pure_nonpure':int(((labs[i]<0)&~strong[i]).sum())}
 train=[]
 for c,ph in TRAIN:train.append(quant(g.parts(only=[OWNER],clip=c,time=ph*g.clip_length(c))[0].points[rows]))
 T=np.array(train);err=np.zeros((2,len(dev),len(TRAIN)))
 for k in range(2):
  rr=dev[labs[dev]==k];assert len(rr)>=20
  for j,Q in enumerate(T):
    R,t=rigid(P[rr],Q[rr]);err[k,:,j]=np.linalg.norm(P[dev]@R.T+t-Q[dev],axis=1)*1000
 E=np.sqrt(np.mean(err**2,axis=2));pure= labs[dev]>=0;pe=E[labs[dev][pure],np.flatnonzero(pure)];wrong=E[1-labs[dev][pure],np.flatnonzero(pure)];mixed=E[:,strong[dev]].min(0)
 # Source-only oracle-fit diagnostic, no candidate fit, no true target labels in saved neutral/pose input.
 out={'scope':'real native Pilot Legs original current source, known material 3D correspondence oracle; geometry-only neutral ROI and deterministic FPS/interleaved material split; true native source W only evaluator labels and source qualification metadata, never passed to future estimator; no held pose read','source_sha256':SHA(SRC),'source_neutral_ROI_criteria_m':{'x_min':.005,'y_min':.63,'y_max':1.04},'actual_ROI_raw_rows':len(idx),'actual_ROI_distinct_neutral_source_positions':len(p),'actual_dev_material_census':census(dev),'actual_held_material_census_metadata_only':census(held),'actual_source_pose_training':TRAIN,'held_actual_pose_roster_unread':HELD,'actual_source_measurement_quantization_mm':STEP*1000,'actual_oracle_pure_group_dev_fit_same_owner_RMS_mm_quantiles':np.quantile(pe,[0,.5,.95,1]).tolist(),'actual_oracle_pure_group_dev_fit_wrong_owner_RMS_mm_quantiles':np.quantile(wrong,[0,.5,.95,1]).tolist(),'actual_oracle_strong_mixed_min_owner_RMS_mm_quantiles':np.quantile(mixed,[0,.5,.95,1]).tolist(),'elapsed_s':time.monotonic()-t0}
 (D/'source-qualification.json').write_text(json.dumps(out,indent=2)+'\n');np.savez_compressed(D/'private-geometry-material-roster.npz',rows=rows,dev=dev,held=held,P=P)
 print(json.dumps(out,indent=2))
if __name__=='__main__':main()
