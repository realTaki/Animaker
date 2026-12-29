"""Joint positive affine cross-view calibration, source-free only; abstain unless all pre-fit gates pass."""
from pathlib import Path
import json,hashlib,itertools,os
import numpy as np
from scipy.optimize import least_squares
H=Path(__file__).resolve().parent;D=Path(os.environ['ANIMAKE_D_REPLAY']).resolve(strict=True);E=Path(os.environ['ANIMAKE_E16_REPLAY']).resolve(strict=True);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();O=H/'alignment';assert not O.exists();O.mkdir(mode=0o700);R=json.loads((H/'tracks/correspondence-receipt.json').read_text());cfg=json.loads((E/'train/camera.json').read_text());assert sha(E/'train/camera.json')==R['camera_sha256'];packet=np.load(H/'tracks/source-free-gauge-system.npz',allow_pickle=False);assert not R['source_truth_depth_read'];A0=packet['design'];b0=packet['constant'];obs=packet['observations'];qrel=packet['normalized_relative'];tracks=[x['observations']for x in R['accepted_source_free_tracks']];span=cfg['span_m'];px=span/128;axes=np.array([c['axes_right_up_back']for c in cfg['train_views']]);normal=R['normalization_from_observed_D_foreground_only'];Aold=json.loads((D/'qualification/silhouette-gauge.json').read_text());prior=[]
for i,old in enumerate(Aold['all_calibrations']):
 prior.extend([old['positive_scale_m_per_rel']*normal[i]['raw_native_mask_spread']/span,(old['positive_scale_m_per_rel']*normal[i]['raw_native_mask_median']+old['offset_m'])/span])
prior=np.asarray(prior);lower=np.tile([1e-4,-.5],6);upper=np.tile([2.,.5],6);initial=np.clip(prior,lower+1e-10,upper-1e-10);rec={'schema':'Q3-e20-cross-view-gauge-alignment-v1','source_free_correspondence_receipt_sha256':sha(H/'tracks/correspondence-receipt.json'),'saved_prior_A_gauge_sha256':sha(D/'qualification/silhouette-gauge.json'),'identifiable':R['identifiable_for_B_fit'],'native_truth_depth_read':False,'B_gauge_fit_executed':False,'B_qualified_source_free':False,'original_A_parameters_normalized':prior.tolist(),'source_free_gate':R['identifiability_gates'],'reason':''}
if not R['identifiable_for_B_fit']:
 rec['reason']='Prospective source-free correspondence graph/anchor spread/rank/leave-one-out gate failed; no B gauge, no metric or geometry/held scoring.';(O/'alignment-receipt.json').write_text(json.dumps(rec,indent=2,sort_keys=True,allow_nan=False)+'\n');print('ABSTAIN',rec['source_free_gate'],'receipt',sha(O/'alignment-receipt.json'));raise SystemExit(0)

def design(ids):
 rows=[];const=[]
 for idx in ids:
  T=tracks[idx];w=np.sqrt(1/(len(T)*(len(T)-1)/2))
  for a,b in itertools.combinations(T,2):
   i,y,x=map(int,obs[a,:3]);j,yj,xj=map(int,obs[b,:3]);A=np.zeros((3,12));A[:,2*i]=axes[i,2]*qrel[i,y,x]*span;A[:,2*i+1]=axes[i,2]*span;A[:,2*j]=-axes[j,2]*qrel[j,yj,xj]*span;A[:,2*j+1]=-axes[j,2]*span;u=axes[i,0]*(x+.5-64)*px+axes[i,1]*(64-y-.5)*px;v=axes[j,0]*(xj+.5-64)*px+axes[j,1]*(64-yj-.5)*px;rows.append(A*w/px);const.append((u-v)*w/px)
 return np.concatenate(rows),np.concatenate(const)
A,b=design(range(len(tracks)));assert np.array_equal(A,A0)and np.array_equal(b,b0)
def solve(M,d):return least_squares(lambda x:M@x+d,initial.copy(),jac=lambda x:M,bounds=(lower,upper),loss='soft_l1',f_scale=1,max_nfev=100,ftol=1e-9,xtol=1e-9,gtol=1e-9)
def rm(M,d,x):return float(np.linalg.norm(M@x+d))
allfit=solve(A,b);CV=[]
for tid in range(len(tracks)):
 train=[t for t in range(len(tracks))if t!=tid];aa,bb=design(train);tt,cc=design([tid]);fit=solve(aa,bb);CV.append({'track_id':tid+1,'A_rms_pixels':rm(tt,cc,prior),'B_leave_one_track_out_rms_pixels':rm(tt,cc,fit.x),'fit_success':bool(fit.success),'nfev':fit.nfev})
va=np.array([q['A_rms_pixels']for q in CV]);vb=np.array([q['B_leave_one_track_out_rms_pixels']for q in CV]);am=float(np.median(va));bm=float(np.median(vb));imp=1-bm/am if am>1e-12 else None;p90=float(np.quantile(vb,.9));ok=bool(allfit.success and np.isfinite(allfit.x).all()and all(q['fit_success']for q in CV)and imp is not None and imp>=.20 and p90<=4);rec.update(B_gauge_fit_executed=True,B_qualified_source_free=ok,B_parameters_normalized_positive_affine=allfit.x.tolist(),B_joint_solver_nfev=allfit.nfev,B_joint_solver_success=bool(allfit.success),A_leave_one_track_out_median_rms_pixels=am,B_leave_one_track_out_median_rms_pixels=bm,B_leave_one_track_out_p90_rms_pixels=p90,leave_one_track_out_median_improvement=imp,leave_one_track_out=CV,reason='Source-free LOTO and solver passed; candidate B gauge sealed before native depth evaluator.'if ok else 'Joint source-free candidate could not meet fixed held-track consistency. No native truth calibration, metric score, or 3D fit.');
if ok:
 mask=np.load(D/'prepared/safe-visible-mask.npz',allow_pickle=False)['mask'];d=np.asarray([span*(allfit.x[2*i]*qrel[i]+allfit.x[2*i+1])for i in range(6)]);valid=mask&np.isfinite(d)&(d>=-span/2)&(d<=span/2);d=np.where(valid,d,np.nan);np.savez_compressed(O/'B-cross-view-gauge-depth.npz',estimated_metric_depth_m=d);rec['B_metric_depth_map_sha256']=sha(O/'B-cross-view-gauge-depth.npz')
(O/'alignment-receipt.json').write_text(json.dumps(rec,indent=2,sort_keys=True,allow_nan=False)+'\n');print('B source-free fit',ok,'LOTO median',am,bm,'p90',p90,'receipt',sha(O/'alignment-receipt.json'))
