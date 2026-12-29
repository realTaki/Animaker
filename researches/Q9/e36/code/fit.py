"""Frozen same KNN4 interpolation. Only actual donor weights returned to estimator."""
from common import *
import argparse,time
p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('out',type=Path);a=p.parse_args();D=a.out
q=json.loads((D/'qualification.json').read_text());assert q['qualified'] and q['private_roster_sha256']==sha(D/'private-geometry-roster.npz')
m,parts,P,F,V,first,iv,owner,joints,ibm=geom(a.source);z=np.load(D/'private-geometry-roster.npz');Q=z['queries'];donors=z['donors'];assert np.array_equal(iv,z['group_inverse']) and np.array_equal(owner,z['owner'])
t=time.monotonic();Wd,dup=source_weights(m,parts,joints,iv,len(V),donors);load=time.monotonic()-t
donor_ix=np.full(len(V),-1,int);donor_ix[donors]=np.arange(len(donors));rec={};result={}
for arm in ('A','B'):
 t=time.monotonic();n=z[arm];d=z[arm.lower()+'d'];assert np.min(d)>0 and np.min(donor_ix[n])>=0
 w=1/d;w/=w.sum(1,keepdims=True);pre=np.einsum('vk,vkj->vj',w,Wd[donor_ix[n]])
 idx=np.argsort(-pre,axis=1,kind='stable')[:,:4];pred=np.zeros_like(pre);row=np.arange(len(Q))[:,None];pred[row,idx]=pre[row,idx]
 pred/=pred.sum(1,keepdims=True)
 assert np.all(np.isfinite(pred)) and np.min(pred)>=0 and np.max(abs(pred.sum(1)-1))<=1e-12 and np.max((pred>0).sum(1))<=4
 wrong=owner[n]!=owner[Q,None];risk=z['risk'];rec[arm]={'elapsed_s':time.monotonic()-t,'query_N':len(pred),'query_any_cross_owner_neighbor_fraction':float(wrong.any(1).mean()),'risk_any_cross_owner_neighbor_fraction':float(wrong[risk].any(1).mean()),'cross_owner_neighbor_slot_fraction':float(wrong.mean()),'risk_cross_owner_neighbor_slot_fraction':float(wrong[risk].mean()),'cross_owner_interpolation_mass_mean':float((wrong*w).sum(1).mean()),'risk_cross_owner_interpolation_mass_mean':float((wrong[risk]*w[risk]).sum(1).mean()),'native_donors_duplicate_W_max_error':dup,'maximum_prediction_sum_abs_error':float(np.max(abs(pred.sum(1)-1))),'max_prediction_active_joint_count':int(np.max((pred>0).sum(1)))}
 result[arm]=pred
np.savez_compressed(D/'private-predictions.npz',queries=Q,A=result['A'],B=result['B'])
rec.update({'source_sha256':SOURCE_SHA,'roster_sha256':q['private_roster_sha256'],'private_prediction_sha256':sha(D/'private-predictions.npz'),'actual_donor_weight_loading_seconds':load,'held_weight_access_in_estimator':False})
dump(D/'candidate-receipt.json',rec);print(rec)
