"""Held original native skin weights and independently read unchanged posed native positions."""
from common import *
import argparse,time
from scipy.spatial.transform import Rotation
p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('out',type=Path);a=p.parse_args();D=a.out;t0=time.monotonic()
q=json.loads((D/'qualification.json').read_text());r=json.loads((D/'candidate-receipt.json').read_text());assert q['qualified'] and sha(D/'private-geometry-roster.npz')==q['private_roster_sha256']==r['roster_sha256'] and sha(D/'private-predictions.npz')==r['private_prediction_sha256']
z=np.load(D/'private-geometry-roster.npz');candidate=np.load(D/'private-predictions.npz');Q=z['queries'];risk=z['risk'];assert np.array_equal(Q,candidate['queries'])
m,parts,P,F,V,first,iv,owner,joints,ibm=geom(a.source);assert np.array_equal(owner,z['owner']) and np.array_equal(iv,z['group_inverse'])
# Held query W first evaluated after candidate/receipt sealed externally.
W,dup=source_weights(m,parts,joints,iv,len(V),Q)
pred={a:candidate[a] for a in ('A','B')};valid={a:bool(np.all(np.isfinite(w)) and np.min(w)>=0 and np.max(abs(w.sum(1)-1))<=1e-12 and np.max((w>0).sum(1))<=4 and w.shape==W.shape)for a,w in pred.items()};assert all(valid.values())
def stats(x):
 return {'mean':float(np.mean(x)),'median':float(np.median(x)),'rms':float(np.sqrt(np.mean(x*x))),'p95':float(np.percentile(x,95)),'max':float(np.max(x))}
def twin_and_truth(turn):
 by_name={p.name:p.points for p in m.parts(turn=turn)};raw=np.vstack([by_name[name][used] for _,name,_,used in parts]);physical=raw[first];return physical[Q],float(np.max(abs(raw-physical[iv])))
roots=z['roots'];sign=np.where(np.arange(len(roots))%2==0,1.,-1.)
def rot(axis,x):return Rotation.from_euler(axis,x,degrees=True).as_matrix()
poses={'rest':None,'Xalt20':{m.nodes[i]['name']:rot('x',20*s) for i,s in zip(roots,sign)},'Yopp25':{m.nodes[i]['name']:rot('y',-25*s) for i,s in zip(roots,sign)},'Zalt15':{m.nodes[i]['name']:rot('z',15*s) for i,s in zip(roots,sign)},'XZalt15_opp12':{m.nodes[i]['name']:rot('x',15*s)@rot('z',-12*s) for i,s in zip(roots,sign)}}
werr={a:np.abs(w-W).sum(1) for a,w in pred.items()}
sets={a:((w>1e-8)&(W>1e-8)).sum(1)/((w>1e-8)|(W>1e-8)).sum(1) for a,w in pred.items()}
per_pose={};per_pose_arrays={a:[] for a in pred};movement=[];rest_truth=None;pose_seconds={}
for pose,turn in poses.items():
 t=time.monotonic();qtrue,twinerr=twin_and_truth(turn);M=move_matrix(m,joints,ibm,turn);ref=lbs(V[Q],W,M)
 err=float(np.max(abs(ref-qtrue)));assert err<=1e-7 and twinerr<=1e-8,(pose,err,twinerr)
 if rest_truth is None:rest_truth=qtrue.copy()
 move=np.linalg.norm(qtrue-rest_truth,axis=1)*1000
 row={'native_LBS_position_max_abs_error_m':err,'native_duplicate_pose_max_abs_error_m':twinerr,'source_movement_mm_full':stats(move),'source_movement_mm_risk':stats(move[risk]),'A':{},'B':{}}
 for arm,w in pred.items():
  y=lbs(V[Q],w,M);e=np.linalg.norm(y-qtrue,axis=1)*1000;row[arm]={'full_mm':stats(e),'risk_mm':stats(e[risk])}
  if pose!='rest':per_pose_arrays[arm].append(e)
 if pose!='rest':movement.append(move)
 per_pose[pose]=row;pose_seconds[pose]=time.monotonic()-t
pooled={a:np.stack(x) for a,x in per_pose_arrays.items()}
metrics={a:{'weights_full_L1':stats(werr[a]),'weights_risk_L1':stats(werr[a][risk]),'joint_set_Jaccard_full':stats(sets[a]),'joint_set_Jaccard_risk':stats(sets[a][risk]),'pooled_nonrest_pose_full_mm':stats(pooled[a].ravel()),'pooled_nonrest_pose_risk_mm':stats(pooled[a][:,risk].ravel())}for a in pred}
oc=[]
for o in np.unique(owner[Q]):
 ix=owner[Q]==o;rr=ix&risk;row={'owner':int(o),'queried':int(ix.sum()),'risk':int(rr.sum())}
 for a in pred:
  row[a]={'full_mean_L1':float(werr[a][ix].mean()),'full_pooled_pose_rms_mm':stats(pooled[a][:,ix].ravel())['rms'],'risk_mean_L1':float(werr[a][rr].mean())if rr.any()else None,'risk_pooled_pose_rms_mm':stats(pooled[a][:,rr].ravel())['rms']if rr.any()else None}
 oc.append(row)
for a in pred:
 metrics[a]['owner_macro_mean_full_L1']=float(np.mean([row[a]['full_mean_L1']for row in oc]));metrics[a]['owner_macro_mean_risk_L1']=float(np.mean([row[a]['risk_mean_L1']for row in oc if row['risk']]))
 metrics[a]['owner_worst_mean_full_L1']=float(max(row[a]['full_mean_L1']for row in oc));metrics[a]['owner_worst_mean_risk_L1']=float(max(row[a]['risk_mean_L1']for row in oc if row['risk']))
 metrics[a]['owner_worst_full_pose_rms_mm']=float(max(row[a]['full_pooled_pose_rms_mm']for row in oc));metrics[a]['owner_worst_risk_pose_rms_mm']=float(max(row[a]['risk_pooled_pose_rms_mm']for row in oc if row['risk']))
A,B=metrics['A'],metrics['B']
pr={'risk_mean_L1_20pct_improve':B['weights_risk_L1']['mean']<=.8*A['weights_risk_L1']['mean'],'risk_mean_L1_drop_ge003':A['weights_risk_L1']['mean']-B['weights_risk_L1']['mean']>=.03,'full_mean_L1_10pct_improve':B['weights_full_L1']['mean']<=.9*A['weights_full_L1']['mean'],'risk_owner_macro_mean_L1_10pct_improve':B['owner_macro_mean_risk_L1']<=.9*A['owner_macro_mean_risk_L1'],'B_absolute_risk_and_full':B['weights_risk_L1']['mean']<=.35 and B['weights_full_L1']['mean']<=.20}
sc={'risk_pooled_pose_RMS_15pct_improve':B['pooled_nonrest_pose_risk_mm']['rms']<=.85*A['pooled_nonrest_pose_risk_mm']['rms'],'full_pooled_pose_RMS_noninferiority':B['pooled_nonrest_pose_full_mm']['rms']<=A['pooled_nonrest_pose_full_mm']['rms'],'risk_pooled_pose_p95_noninferiority':B['pooled_nonrest_pose_risk_mm']['p95']<=A['pooled_nonrest_pose_risk_mm']['p95']}
rec={'source_sha256':SOURCE_SHA,'qualification':q,'candidate':r,'native_source_held_duplicate_normalized_weight_max_error':dup,'native_source_true_active_joint_count_max':int((W>0).sum(1).max()),'candidate_legal':valid,'full_query_N':len(Q),'risk_N':int(risk.sum()),'native_pose_diagnostics':per_pose,'native_nonrest_movement_mm_full':stats(np.stack(movement).ravel()),'native_nonrest_movement_mm_risk':stats(np.stack(movement)[:,risk].ravel()),'metrics':metrics,'owner_rows':oc,'primary_gates':{k:bool(v)for k,v in pr.items()},'secondary_gates':{k:bool(v)for k,v in sc.items()},'scope_pass':bool(all(pr.values()) and all(sc.values())),'owner_improvement_full_L1_count':sum(row['B']['full_mean_L1']<row['A']['full_mean_L1']for row in oc),'owner_improvement_risk_L1_count':sum(row['B']['risk_mean_L1']<row['A']['risk_mean_L1']for row in oc if row['risk']),'query_error_direction_counts':{group:{'improved':int((werr['B'][sel]<werr['A'][sel]-1e-12).sum()),'worse':int((werr['B'][sel]>werr['A'][sel]+1e-12).sum()),'tie':int((abs(werr['B'][sel]-werr['A'][sel])<=1e-12).sum())}for group,sel in [('full',np.ones(len(Q),bool)),('risk',risk)]},'time_evaluate_s':time.monotonic()-t0,'per_pose_eval_seconds':pose_seconds}
dump(D/'result.json',rec)
# Source-derived numeric arrays remain private; needed for exact sealed independent aggregation.
np.savez_compressed(D/'private-evaluation-errors.npz',queries=Q,risk=risk,weight_A=werr['A'],weight_B=werr['B'],pose_A=pooled['A'],pose_B=pooled['B'])
print({k:v for k,v in rec.items() if k in ['metrics','primary_gates','secondary_gates','scope_pass','query_error_direction_counts','owner_improvement_full_L1_count','owner_improvement_risk_L1_count','time_evaluate_s']})
