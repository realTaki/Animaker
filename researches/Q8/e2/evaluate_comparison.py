"""Independent pure source evaluator only after frozen blind A/M output."""
import json,hashlib
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
H=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
J=lambda p:json.loads(Path(p).read_text())
q=J(D/'source-qualification.json');assert q['qualified']
fr=J(D/'candidate-output-freeze.json');assert H(D/'candidates.json')==fr['candidate_sha256']
assert H(D/'private-source-truth.json')==q['private_truth_sha256']
truth=J(D/'private-source-truth.json')['cases'];cand=J(D/'candidates.json')
assert cand['source_blind_sha256']==q['blind_observations_sha256']
assert len(truth)==len(cand['rows'])==28
assert H(D/'source.glb')==q['source_sha256']
with np.load(D/'inverse-input/native-decoder-73.npz',allow_pickle=False)as f:B=np.ascontiguousarray(f['Bactive'])
assert np.isfinite(B).all()and B.shape==(4,9524,3)
by={r['id']:r for r in cand['rows']};assert len(by)==28 and set(by)=={r['id']for r in truth}
rows=[]
for r in truth:
 true=np.asarray(r['actual_author_coeff'],float)
 D0=np.einsum('v,vnd->nd',true,B,optimize=False);active=np.linalg.norm(D0,axis=1)>.00005
 assert active.any() and r['actual_full_P_cache_max_m']<=1e-9 and r['actual_original_I_exact']
 arms={}
 for arm in ('A','M'):
  a=by[r['id']][arm];c=np.asarray(a['coeff'],float)
  assert c.shape==(4,)and np.isfinite(c).all()and np.all((c>=0)&(c<=1))and a['native_paired_view_calls']<=81 and np.isfinite(a['objective'])
  d=np.linalg.norm(np.einsum('v,vnd->nd',c-true,B,optimize=False),axis=1)*1000
  arms[arm]={**a,'coeff_mae':float(abs(c-true).mean()),'actual_source_moved_RMS_mm':float(np.sqrt(np.mean(d[active]**2)))}
 rows.append({'id':r['id'],'clip':r['clip'],'source_coeff':true.tolist(),'source_true_vector_loss':r['actual_true_vector_loss'],'source_active_rows':int(active.sum()),'arms':arms})
def aggregate(x,arm):
 return {'coeff_mae':float(np.mean([a['arms'][arm]['coeff_mae']for a in x])),'mean_moved_RMS_mm':float(np.mean([a['arms'][arm]['actual_source_moved_RMS_mm']for a in x])),'mean_feature_loss':float(np.mean([a['arms'][arm]['objective']for a in x])),'exact_zero_loss_rows':sum(a['arms'][arm]['objective']==0 for a in x),'actual_forward_calls':sum(a['arms'][arm]['native_paired_view_calls']for a in x),'actual_inverse_wall_s':float(sum(a['arms'][arm]['inverse_s']for a in x))}
per={}
for cl in ('Joyful smile','Natural blink','Closed-lip smile','Calm gaze'):
 x=[r for r in rows if r['clip']==cl];assert len(x)==7
 a,m=(aggregate(x,arm)for arm in ('A','M'))
 per[cl]={'A':a,'M':m,'A_absolute':a['coeff_mae']<=.08 and a['mean_moved_RMS_mm']<=1.,'M_absolute':m['coeff_mae']<=.08 and m['mean_moved_RMS_mm']<=1.,'M_noninferior':m['coeff_mae']<=a['coeff_mae']+.02 and m['mean_moved_RMS_mm']<=a['mean_moved_RMS_mm']+.10}
a,m=(aggregate(rows,arm)for arm in ('A','M'))
g={'M_all_absolute':all(x['M_absolute']for x in per.values()),'M_moved_RMS_20pct_and_.10mm_gain':m['mean_moved_RMS_mm']<=.8*a['mean_moved_RMS_mm'] and a['mean_moved_RMS_mm']-m['mean_moved_RMS_mm']>=.10,'M_feature_loss_20pct_gain':a['mean_feature_loss']>0 and m['mean_feature_loss']<=.8*a['mean_feature_loss'],'M_all_per_clip_noninferior':all(x['M_noninferior']for x in per.values())}
out={'scope':'Same source 28 new author-trajectory pure subframes only. Source known actual native expression geometry; no learned or mixed/held result, no external/generalization claim.','actual_candidate_sha256':H(D/'candidates.json'),'actual_truth_sha256':H(D/'private-source-truth.json'),'actual_rows':rows,'A_absolute':all(x['A_absolute']for x in per.values()),'M_absolute':all(x['M_absolute']for x in per.values()),'actual_per_clip':per,'actual_aggregate':{'A':a,'M':m},'all_source_true_loss_zero':all(r['source_true_vector_loss']==0 for r in rows),'comparative_gates':g,'scoped_M_advantage':all(g.values()),'source_unchanged':H(D/'source.glb')==q['source_sha256']}
with (D/'actual-result.json').open('x')as f:json.dump(out,f,indent=2,allow_nan=False);f.write('\n')
print(json.dumps({k:v for k,v in out.items()if k!='actual_rows'},indent=2),flush=True)
