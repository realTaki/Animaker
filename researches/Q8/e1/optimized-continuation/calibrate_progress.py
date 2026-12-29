"""Pure development qualification before B training and all held data."""
from inverse_solver import *
t=time.monotonic();m=Cache();setup=time.monotonic()-t;rows=[]
for r in m.dev:
 c,a=m.direct(r['feature']);true=np.asarray(r['author_coeff']);D0=np.einsum('v,vnd->nd',true,m.d['Bactive'],optimize=False)
 d=np.linalg.norm(np.einsum('v,vnd->nd',c-true,m.d['Bactive'],optimize=False),axis=1)*1000
 active=np.linalg.norm(D0,axis=1)>.00005
 rows.append(dict(clip=r['pure_clip'],source_coeff=true.tolist(),candidate=c.tolist(),coeff_mae=float(abs(c-true).mean()),actual_moved_RMS_mm=float(np.sqrt(np.mean(d[active]**2)))if active.any()else None,**a))
 with (D/'pure-A-calibration-progress.jsonl').open('a')as log:
  log.write(json.dumps(rows[-1],allow_nan=False)+'\n');log.flush()
 print('actual pure development row',len(rows),r['pure_clip'],rows[-1]['native_paired_view_calls'],flush=True)
metrics={}
for cl in {r['clip']for r in rows}:
 rr=[r for r in rows if r['clip']==cl]
 metrics[cl]={'coeff_mae':float(np.mean([r['coeff_mae']for r in rr])),'moved_RMS_mm':float(np.mean([r['actual_moved_RMS_mm']for r in rr if r['actual_moved_RMS_mm']is not None]))}
qualified=all(r['coeff_mae']<=.08 and r['moved_RMS_mm']<=1 for r in metrics.values())
report={'scope':'Actual pure source development A validation only, before learned B or any held acquisition','cache_sha256':H(C/'cache-receipt.json'),'setup_s':setup,'pure_A_rows':rows,'pure_A_per_clip':metrics,'gate':qualified,'wall_s':time.monotonic()-t}
write(D/'pure-A-calibration.json',report)
print('A pure development',metrics,qualified,flush=True)
if not qualified:raise SystemExit(0)
W,dt=m.fit_ridge()
np.save(D/'B-ridge-model.npy',W,allow_pickle=False)
write(D/'calibration-freeze.json',{'scope':'Actual A pure guard qualified, fixed B ridge trained on pure 21 rows ONLY, no held input.','pure_A_sha256':H(D/'pure-A-calibration.json'),'pure_data_sha256':H(C/'pure-data.json'),'cache_sha256':H(C/'cache-receipt.json'),'B_map_sha256':H(D/'B-ridge-model.npy'),'B_train_s':dt,'B_coefficients':list(W.shape),'B_map_bytes':W.nbytes,'B_lambda':.01,'B_training_rows':len(m.train),'no_held_acquisition':True})
