"""Actual native held width evaluator; target original dense widths first measured here after prediction freeze."""
from native_profiles import *
import argparse,time
p=argparse.ArgumentParser();p.add_argument('source_root');p.add_argument('target',type=Path);p.add_argument('pred',type=Path);p.add_argument('out',type=Path);a=p.parse_args();T=a.target;R=a.pred;O=a.out;O.mkdir(parents=True,exist_ok=True);t0=time.monotonic()
q=json.loads((T/'qualification-receipt.json').read_text());r=json.loads((R/'candidate-receipt.json').read_text());assert q['qualified'] and q['private_observations_sha256']==sha(T/'private-observations.json')==r['target_observed_input_sha256'] and r['private_prediction_sha256']==sha(R/'private-predictions.json') and not r['target_native_geometry_or_hidden_widths_read']
packet=json.loads((T/'private-observations.json').read_text());pred=json.loads((R/'private-predictions.json').read_text());pred={(z['source'],z['owner']):z for z in pred};recs={(z['source'],z['owner']):z for z in r['rows']};assert len(pred)==8 and len(packet)==8
def stat(x):
 x=np.array(x)
 if not len(x):return {'N':0,'mean_mm':None,'RMS_mm':None,'P95_mm':None,'max_mm':None}
 return {'N':len(x),'mean_mm':float(np.mean(x)),'RMS_mm':float(np.sqrt(np.mean(x*x))),'P95_mm':float(np.percentile(x,95)),'max_mm':float(np.max(x))}
out=[];pool={a:{k:[] for k in ('all','near_root','near_tip')}for a in ('A','B')};private=[];max_observed_readback=0.
for src in ('Kimi','Akari-Kira'):
 rr,_=rings(a.source_root,src);lookup={r0['owner']:r0 for r0 in rr}
 for z in [s for s in packet if s['source']==src]:
  o=z['owner'];orig=lookup[o];t=np.asarray(z['arc_t_all']);ix=np.asarray(z['observed_rows']);h=np.asarray(z['held_rows']);w=np.asarray(z['observed_width_mm']);assert np.array_equal(t,orig['t']) and len(t)==orig['rings'] and set(ix).isdisjoint(h) and np.array_equal(np.sort(np.r_[ix,h]),np.arange(len(t)))
  # Exact native held widths only now. Observed widths independently measured as input integrity check.
  native_observed=widths(orig,ix);oe=float(np.max(abs(native_observed-w)));max_observed_readback=max(max_observed_readback,oe);assert oe<=1e-10
  truth=widths(orig,h);assert np.all(np.isfinite(truth))and truth.min()>0;den=float(truth.max());pk_true=int(h[np.argmax(truth)]);near0=t[h]<=.20;near1=t[h]>=.80
  z0=pred[src,o];row={'source':src,'owner':o,'source_rings':len(t),'held_count':len(h),'observed_count':len(ix),'observed_root_class':z['root_class_observed'],'selected_family':recs[src,o]['selected_family'],'held_near_root_count':int(near0.sum()),'held_near_tip_count':int(near1.sum()),'actual_max_held_width_mm':den,'actual_held_peak_arc_fraction':float(t[pk_true]),'source_observed_width_replay_abs_mm':oe};dp={}
  for arm in ('A','B'):
   y=np.array(z0[arm]);assert y.shape==t.shape and np.all(np.isfinite(y))and y.min()>=0 and np.max(abs(y[[0,-1]]-w[[0,-1]]))<=1e-9
   err=abs(y[h]-truth);pk=int(h[np.argmax(y[h])]);row[arm]={'held':stat(err),'near_root':stat(err[near0]),'near_tip':stat(err[near1]),'normalized_MAE':float(np.mean(err)/den),'observed_train_MAE_mm':float(np.mean(abs(y[ix]-w))),'held_peak_width_abs_error_mm':float(abs(y[h].max()-den)),'held_peak_arc_fraction_abs_error':float(abs(t[pk]-t[pk_true]))}
   for k,ar in [('all',err),('near_root',err[near0]),('near_tip',err[near1])]:pool[arm][k].append(ar)
   dp[arm+'_held_error']=err.tolist()
  private.append({'source':src,'owner':o,'held_indices':h.tolist(),'held_actual_width_mm':truth.tolist(),**dp});out.append(row);print(src,o,row['A']['held']['mean_mm'],row['B']['held']['mean_mm'],flush=True)
metrics={a:{k:stat(np.concatenate(v))for k,v in d.items()}for a,d in pool.items()}
macro={a:float(np.mean([z[a]['normalized_MAE']for z in out]))for a in ('A','B')}
sourcemacro={s:{a:float(np.mean([z[a]['normalized_MAE']for z in out if z['source']==s]))for a in ('A','B')}for s in ('Kimi','Akari-Kira')}
A=metrics['A'];B=metrics['B'];ga={'B_pooled_MAE_relative15_abs020mm':B['all']['mean_mm']<=.85*A['all']['mean_mm']and A['all']['mean_mm']-B['all']['mean_mm']>=.20,'B_piece_macro_normalized_relative15':macro['B']<=.85*macro['A'],'B_near_tip_MAE_noninferior':B['near_tip']['mean_mm']<=A['near_tip']['mean_mm'],'B_worst_max_le110pct':B['all']['max_mm']<=1.10*A['all']['max_mm'],'B_each_source_macro_le105pct':all(x['B']<=1.05*x['A']for x in sourcemacro.values())}
rec={'exact_source_independent_observed_readback_mm':max_observed_readback,'candidate_complete_eight':len(out)==8,'source_development_library_freeze_sha256':r['source_development_library_sha256'],'target_observed_input_sha256':r['target_observed_input_sha256'],'private_prediction_sha256':r['private_prediction_sha256'],'selected_pieces':len(out),'observed_rows':sum(x['observed_count']for x in out),'held_rows':sum(x['held_count']for x in out),'metrics':metrics,'piece_macro_normalized_MAE':macro,'source_macro_normalized_MAE':sourcemacro,'piece_rows':out,'primary_gates':{k:bool(v)for k,v in ga.items()},'scope_pass':bool(all(ga.values())),'actual_eval_seconds':time.monotonic()-t0}
dump(O/'private-held-values.json',private);dump(O/'result.json',rec);print({k:v for k,v in rec.items()if k!='piece_rows'},flush=True)
