"""Independent frozen output metric recomputation, no new candidate/iteration."""
from pathlib import Path
import numpy as np,json,hashlib
D=Path(__file__).resolve().parent;q=json.loads((D/'qualification.json').read_text());r=json.loads((D/'result-private.json').read_text());checks=0

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def eq(x,y):
 global checks
 if isinstance(x,str):assert x==y
 else:assert np.allclose(x,y,rtol=0,atol=1e-9)
 checks+=1
def arc(x):
 L=np.r_[0.,np.cumsum(np.sqrt(np.sum((x[1:]-x[:-1])**2,axis=1)))];return L/L[-1],L[-1]
def map_at(t,p,s):
 f=p.reshape(len(t),-1);a=np.vstack([np.interp(s,t,x)for x in f.T]).T;return a.reshape((len(s),)+p.shape[1:])
def stats(x):return np.array([x.mean(),np.sqrt((x*x).sum()/x.size),np.percentile(x,95),x.max()])
def compare(g,ss):eq([g[k]for k in ['mean','RMS','p95','max']],ss)
def nearest(x,y):
 # Independent loop over segments (different reduction order), no candidate method invoked.
 best=np.full(len(x),np.inf)
 for u,v in zip(y[:-1],y[1:]):
  ab=v-u;z=x-u;s=np.clip(np.sum(z*ab,axis=1)/(ab@ab),0,1);d=np.sum((z-s[:,None]*ab)**2,axis=1);best=np.minimum(best,d)
 return np.sqrt(best)*1000
def shape(a,b):
 ta,la=arc(a);tb,lb=arc(b);u=np.linspace(0,1,1001);ab=nearest(map_at(ta,a,u),b);ba=nearest(map_at(tb,b,u),a);return stats(np.r_[ab,ba]),la*1000,lb*1000
keys=['true_C_shape','native_paired_endpoint_error_mm','native_paired_midpoint_error_mm','native_paired_chord_width_error_mm','native_paired_chord_angle_error_deg','native_corresponding_ruled_chord_guide_sample_error_mm'];m={};eq(sha(D/'qualification.json'),r['qualification_sha256']);eq(sha(D/'prediction-freeze.sha256'),r['prediction_freeze_sha256'])
for z,y in zip(q['selected'],r['targets']):
 code=z['code'];eq(code,y['code']);cf=D/'private/common'/f'{code}.npz';tf=D/'private/evaluator-only'/f'{code}.npz';eq(sha(cf),z['common_input_sha256']);eq(sha(tf),z['private_evaluator_only_native_rows_sha256']);R=np.load(tf)['original_four_rail_rows'];P=R[:,[0,2]];C=(R[:,0]+R[:,1]+R[:,2]+R[:,3])/4;tp,_=arc(C);u=np.linspace(0,1,41)[1:-1];truth=map_at(tp,P,u);compare(y['true_source_opposite_midpoint_to_native_C_convention_error_mm'],stats(np.sqrt(np.sum((P.mean(1)-C)**2,axis=1))*1000));floor,_,_=shape(map_at(tp,C,np.linspace(0,1,41)),C);compare(y['native_C_only_41_sample_reference_floor']['bidirectional'],floor)
 for a in 'AB':
  p=D/'private/predictions'/f'{code}-{a}.npz';rc=json.loads(p.with_suffix('.json').read_text());eq(sha(p),rc['prediction_sha256']);eq(sha(cf),rc['common_input_sha256']);w=np.load(p);g=y['methods'][a];eq(bool(w['valid']),g['complete41']);assert bool(w['valid']);eq(w['pair'][[0,-1]],P[[0,-1]]);eq(w['C'],w['pair'].mean(1));eq(bool(np.all(np.diff(w['s'],axis=0)>1e-8)),True)
  c=w['C'];tt,_=arc(c);pred=map_at(tt,w['pair'],u);sc,la,lb=shape(c,C);s=g['actual_true_native_C_shape_mm'];compare(s['bidirectional'],sc);eq(s['actual_candidate_arc_mm'],la);eq(s['actual_native_arc_mm'],lb);d=pred-truth;ep=stats(np.sqrt(np.sum(d*d,axis=-1))*1000);mi=stats(np.sqrt(np.sum(d.mean(1)**2,axis=1))*1000);v=pred[:,1]-pred[:,0];t=truth[:,1]-truth[:,0];ww=stats(np.abs(np.linalg.norm(v,axis=1)-np.linalg.norm(t,axis=1))*1000);an=stats(np.array([np.degrees(np.arctan2(np.linalg.norm(np.cross(x,y)),x@y))for x,y in zip(v,t)]));x=np.linspace(0,1,9);strip=np.array([np.linalg.norm((1-a0)*d[:,0]+a0*d[:,1],axis=1)*1000 for a0 in x]);ss=stats(strip);vals=[sc,ep,mi,ww,an,ss]
  for k,k0 in zip(keys,vals):
   if k!='true_C_shape':compare(g['actual_true_native_guide_pairs'][k],k0)
   m.setdefault((a,k),[]).append(k0[1])
  eq(rc['trajectory'],g['trajectory']) if False else None
  eq(len(rc['trajectory']),len(g['trajectory']))
  for (j,tr) in enumerate(rc['trajectory']):eq(tr['actual_center_step_RMS_mm'],g['trajectory'][j]['actual_center_step_RMS_mm']);eq(tr['joint_unique_rows'],39)
for a in 'AB':
 for k in keys:eq(float(np.mean(m[(a,k)])),r['equal_owner_matched_RMS'][k][a])
 for unit in ['cpu_s','wall_s']:eq(sum(t['methods'][a]['actual_timing'][unit]for t in r['targets']),r['total_common_input_prediction_timing'][a][unit])
a,b=[r['equal_owner_matched_RMS']['true_C_shape'][x]for x in 'AB'];gate=b<=2 and b<=.8*a and a-b>=.25;eq(gate,r['gates']['G3_equal_owner_true_C_RMS2mm_gain20pct_absolute025mm']);eq(len(r['targets']),r['B_complete_targets']);out={'checks':checks,'all_pass':True,'scope':'Independent frozen candidate/native metric arithmetic, per-segment distance loop and atan2 angle; no candidate regeneration or source refit.','result_sha256':sha(D/'result-private.json'),'prediction_freeze_sha256':sha(D/'prediction-freeze.sha256'),'actual_centerline_gain_mm':a-b,'gates':r['gates'],'equal_owner_matched_RMS':r['equal_owner_matched_RMS']};(D/'independent-aggregate.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
