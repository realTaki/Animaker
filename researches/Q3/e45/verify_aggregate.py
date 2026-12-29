"""Independent arithmetic on frozen actual predicted/true counterpart arrays. No predictor rerun."""
from pathlib import Path
import hashlib,json,numpy as np
D=Path(__file__).resolve().parent;q=json.loads((D/'qualification.json').read_text());r=json.loads((D/'result-private.json').read_text());checks=0
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def eq(x,y):
 global checks
 if isinstance(x,str):assert x==y
 else:assert np.allclose(x,y,rtol=0,atol=1e-10)
 checks+=1
def rms(x):return float(np.sqrt(np.sum(x*x)/np.size(x)))
def summary(x):return [float(np.mean(x)),rms(x),float(np.percentile(x,95)),float(np.max(x))]
keys=['mean','RMS','p95','max'];metrics=['native_endpoint_distance_mm','native_arc_position_error_mm','native_chord_width_absolute_error_mm','native_signed_chord_angle_error_deg','native_midpoint_error_mm'];agg={}
eq(sha(D/'qualification.json'),r['qualification_sha256']);eq(sha(D/'prediction-freeze.sha256'),r['prediction_freeze_sha256'])
for z,t in zip(q['selected'],r['targets']):
 code=t['code'];eq(code,z['code']);cf=D/'private/common'/f'{code}.npz';ef=D/'private/evaluator-only'/f'{code}.npz';eq(sha(cf),z['common_input_sha256']);eq(sha(ef),z['evaluator_only_native_pair_sha256']);c=np.load(cf);v=np.load(ef);idx=np.arange(2,len(c['t'])-2);truth=v['native_pair_xyz'][idx];s=v['native_pair_s'][idx];B=np.load(D/'private/predictions'/f'{code}-B.npz');sel=B['valid'];eq(int(sel.sum()),t['B_covered']);eq(float(sel.mean()),t['B_coverage_fraction']);eq(bool(np.all(np.diff(B['s'][sel],axis=0)>1e-8)),t['B_monotonic_order']);truth=truth[sel];s=s[sel];true_chord=truth[:,1]-truth[:,0]
 for a in 'AB':
  p=D/'private/predictions'/f'{code}-{a}.npz';rr=json.loads(p.with_suffix('.json').read_text());eq(sha(p),rr['output_sha256']);eq(sha(cf),rr['common_sha256']);x=np.load(p);eq(x['rows'],idx);eq(x['endpoints'],v['native_pair_xyz'][[0,-1]]);P=x['xyz'][sel];ch=P[:,1]-P[:,0];distance=np.sqrt(np.sum((P-truth)**2,axis=-1))*1000;ar=abs(x['s'][sel]-s)*c['rail_length_m']*1000;w=abs(np.sqrt(np.sum(ch**2,axis=1))-np.sqrt(np.sum(true_chord**2,axis=1)))*1000;angle=np.array([np.degrees(np.arctan2(np.linalg.norm(np.cross(b,u)),b@u)) for b,u in zip(ch,true_chord)]);mid=np.sqrt(np.sum(((P-truth).sum(1)*500)**2,axis=1));values=[distance,ar,w,angle,mid]
  for k,arr in zip(metrics,values):
   old=t['matched'][a][k];vals=summary(arr);eq(vals,[old[h]for h in keys]);agg.setdefault((k,a),[]).append(vals[1])
for k in metrics:
 for a in 'AB':eq(float(np.mean(agg[(k,a)])),r['equal_owner_matched_RMS'][k][a])
eq(sum(z['interior_queries']for z in r['targets']),r['total_interior_native_paired_rows']);eq(sum(z['B_covered']for z in r['targets']),r['B_matched_native_paired_rows']);a,b=[r['equal_owner_matched_RMS'][metrics[0]][k]for k in 'AB'];eq(a-b,r['equal_owner_native_endpoint_RMS_improvement_mm']);eq(1-b/a,r['equal_owner_native_endpoint_RMS_improvement_fraction'])
for a in 'AB':
 for unit in ['cpu_s','wall_s']:eq(sum(t['method_timing'][a][unit]for t in r['targets']),r['total_timing_by_arm'][a][unit])
x={'checks':checks,'all_pass':True,'scope':'Independent static scalar recomputation from sealed actual correspondence and native true rows; atan2 angle independent of original arccos, no fit/source rerun.','result_sha256':sha(D/'result-private.json'),'prediction_freeze_sha256':sha(D/'prediction-freeze.sha256'),'paired_rows':r['total_interior_native_paired_rows'],'matched_rows':r['B_matched_native_paired_rows'],'equal_owner_matched_RMS':r['equal_owner_matched_RMS'],'gates':r['gates']};(D/'independent-aggregate.json').write_text(json.dumps(x,indent=2)+'\n');print(json.dumps(x,indent=2))
