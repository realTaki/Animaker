"""Independent source acquisition after pure A/B calibration is frozen.
Only blind 73-features and opaque IDs released to fitter; truth lives in evaluator directory."""
from final_features import *
freeze=js(D/'calibration-freeze.json')
assert H(D/'B-ridge-model.npy')==freeze['B_map_sha256'] and H(D/'pure-A-calibration.json')==freeze['pure_A_sha256']
assert js(D/'pure-A-calibration.json')['gate']
n=Native();m=Mouth(n)
fractions=(.173,.317,.431,.583,.727,.863)
# Fixed order permutation to hide clip grouping from fitter; no dependence on source observations.
order=np.random.default_rng(20261229).permutation(18).tolist()
roster=[(cl,frac)for cl in HELD for frac in fractions]
truth=[];blind=[];mixed={cl:0 for cl in HELD}
for i,j in enumerate(order):
 cl,frac=roster[j];tt=frac*n.m.clip_length(cl);tic=time.monotonic()
 co=native_profile(n.m,cl,tt);p,_=n.read_actual(cl,tt);native_s=time.monotonic()-tic
 inside=bool(np.all(co>=0)&np.all(co<=1));num=int((co>.05).sum())
 if num>=2:mixed[cl]+=1
 f,render_s,feature_s=actual_features(n,m,p)
 uid=f'case-{i:02d}'
 entry={'id':uid,'clip':cl,'fraction':frac,'time_s':tt,'source_coeff':co.tolist(),'source_P_sha256':array_sha(p),'actual_active_count':num,'source_control_in_domain':inside,'source_feature_available':f is not None,'source_native_read_s':native_s,'shared_mask_render_s':render_s,'shared_feature_s':feature_s}
 truth.append(entry)
 blind.append({'id':uid,'feature':None if f is None else f.tolist()})
q=all(t['source_control_in_domain']and t['source_feature_available']for t in truth)and all(n>=3 for n in mixed.values())
out=D/'evaluation-private';out.mkdir(exist_ok=False)
write(out/'held-truth.json',{'scope':'Private actual source author held coefficients and P identity; NEVER input to estimator.', 'source_sha256':SOURCE_SHA,'calibration_freeze_sha256':H(D/'calibration-freeze.json'),'cases':truth,'actual_mixed_states_per_clip':mixed,'qualified':q})
write(D/'held-source-qualification.json',{'scope':'Candidate-independent source held cohort qualification ONLY; no clip names/time/coefficients in fitter input. Source truth separate.', 'actual_source_rows':len(truth),'all_source_domain_and_observation_qualified':all(t['source_control_in_domain']and t['source_feature_available']for t in truth),'each_clip_mixed_count_at_least3':all(n>=3 for n in mixed.values()),'qualified':q,'held_truth_sha256':H(out/'held-truth.json'),'out_of_domain_GazeUp':'abstain by source known unsupported name, not automatic detection; not acquired'})
if q:write(D/'held-measurements.json',{'scope':'Opaque case IDs and same 73 observed feature vector only; no truth, clip or source time.','cases':blind})
print('held source qualified',q,'source mixed count values',list(mixed.values()),flush=True)
