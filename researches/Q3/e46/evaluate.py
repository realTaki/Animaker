"""Native true original centerline/paired chord correspondence evaluated only after frozen rail-only predictions."""
from pathlib import Path
import subprocess,time,json,numpy as np,hashlib
from rail_ops import arc,interp
D=Path(__file__).resolve().parent;T=np.linspace(0,1,41);U=np.linspace(0,1,1001);W=np.linspace(0,1,9)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rm(v):return float(np.sqrt(np.mean(v**2)))
def stats(v):return {'mean':float(np.mean(v)),'RMS':rm(v),'p95':float(np.percentile(v,95)),'max':float(np.max(v))}
def resample(t,x,s):
 a=x.reshape(len(t),-1);return np.column_stack([np.interp(s,t,a[:,i])for i in range(a.shape[1])]).reshape((len(s),)+x.shape[1:])
def nearest_segment(P,Q):
 A=Q[:-1];E=Q[1:]-A;l=np.sum(E*E,axis=1);assert np.all(l>0);d=P[:,None]-A[None];t=np.clip(np.einsum('nki,ki->nk',d,E)/l,0.,1.);r=d-t[...,None]*E[None];return np.sqrt(np.min(np.sum(r*r,axis=2),axis=1))*1000

def cshape(a,b):
 ta,la=arc(a);tb,lb=arc(b);a1=resample(ta,a,U);b1=resample(tb,b,U);ab=nearest_segment(a1,b);ba=nearest_segment(b1,a);return {'bidirectional':stats(np.r_[ab,ba]),'candidate_to_native':stats(ab),'native_to_candidate':stats(ba),'actual_candidate_arc_mm':la*1000,'actual_native_arc_mm':lb*1000,'actual_abs_arc_difference_mm':abs(la-lb)*1000}
def pairmetrics(pair,C,P,truthC):
 tc,_=arc(C);tt,_=arc(truthC);a=resample(tc,pair,T)[1:-1];b=resample(tt,P,T)[1:-1];e=np.linalg.norm(a-b,axis=-1)*1000;mid=np.linalg.norm((a-b).mean(1),axis=-1)*1000;ch=a[:,1]-a[:,0];tr=b[:,1]-b[:,0];n=np.linalg.norm(ch,axis=1);m=np.linalg.norm(tr,axis=1);c=np.einsum('ij,ij->i',ch,tr)/np.maximum(n*m,1e-30);theta=np.degrees(np.arccos(np.clip(c,-1,1)));w=np.abs(n-m)*1000;aa=a[:,0,None]*(1-W[None,:,None])+a[:,1,None]*W[None,:,None];bb=b[:,0,None]*(1-W[None,:,None])+b[:,1,None]*W[None,:,None];strip=np.linalg.norm(aa-bb,axis=-1)*1000
 return {'native_paired_endpoint_error_mm':stats(e),'native_rail_endpoint_RMS_mm':[rm(e[:,i])for i in range(2)],'native_paired_midpoint_error_mm':stats(mid),'native_paired_chord_width_error_mm':stats(w),'native_paired_chord_angle_error_deg':stats(theta),'native_corresponding_ruled_chord_guide_sample_error_mm':stats(strip),'normalized_C_gauge_interior_rows':39,'native_chord_guide_samples':len(strip)*len(W)}
def main():
 tm=time.monotonic();assert not(D/'result-private.json').exists() and (D/'prediction-freeze.sha256').exists();subprocess.run(['sha256sum','-c','prediction-freeze.sha256'],cwd=D,check=True,stdout=subprocess.DEVNULL);q=json.loads((D/'qualification.json').read_text());assert q['qualified'] and not q['unknown_native_C_computed'] and not q['A_B_candidate_written'] and not q['native_true_pair_errors_read'];rows=[]
 for row in q['selected']:
  code=row['code'];path=D/'private/common'/f'{code}.npz';common=np.load(path);assert sha(path)==row['common_input_sha256'] and set(common.files)=={'rails','rail_length_m'};rail=common['rails'];dd={};rr={}
  for arm in 'AB':
   p=D/'private/predictions'/f'{code}-{arm}.npz';r=json.loads(p.with_suffix('.json').read_text());v=np.load(p);assert sha(p)==r['prediction_sha256'] and sha(path)==r['common_input_sha256'] and not r['true_native_C_or_pairs_read'];valid=bool(v['valid']);assert valid==r['complete41'] and v['s'].shape==(41,2) and v['pair'].shape==(41,2,3) and v['C'].shape==(41,3)
   if valid:
    assert np.array_equal(v['pair'][[0,-1]],rail[:,[0,-1]].transpose(1,0,2)) and np.array_equal(v['C'],v['pair'].mean(1));assert np.all(np.diff(v['s'],axis=0)>1e-8) and np.array_equal(v['s'][[0,-1]],[[0,0],[1,1]]);assert all(np.array_equal(v['pair'][:,j],interp(rail[j],v['s'][:,j]))for j in range(2));assert len(r['trajectory'])==(4 if arm=='B' else 0)
   else:assert arm=='B' and np.isnan(v['pair']).all() and np.isnan(v['s']).all() and r['abstain_reason']
   dd[arm]=v;rr[arm]=r
  # Native unknown C and actual row identities read in evaluator for the first time after all eight prediction seal hashes read back.
  p=D/'private/evaluator-only'/f'{code}.npz';assert sha(p)==row['private_evaluator_only_native_rows_sha256'];Z=np.load(p)['original_four_rail_rows'];native_pair=Z[:,[0,2]];native_C=Z.mean(1);assert len(Z)==row['rings'] and np.array_equal(native_pair[[0,-1]],rail[:,[0,-1]].transpose(1,0,2));mid=native_pair.mean(1);tc,LC=arc(native_C);sampling_floor=cshape(resample(tc,native_C,T),native_C);original_arc_s=np.stack([arc(native_pair[:,j])[0]for j in range(2)],axis=1);resamp_truth=np.stack([interp(rail[j],original_arc_s[:,j])for j in range(2)],axis=1);resamp_floor=stats(np.linalg.norm(resamp_truth-native_pair,axis=-1)*1000)
  modes={}
  for arm in 'AB':
   v=dd[arm];r=rr[arm];valid=bool(v['valid']);o={'complete41':valid,'trajectory':r['trajectory'],'abstain_reason':r['abstain_reason'],'actual_timing':r['actual_timing']}
   if valid:o.update({'actual_true_native_C_shape_mm':cshape(v['C'],native_C),'actual_true_native_guide_pairs':pairmetrics(v['pair'],v['C'],native_pair,native_C)})
   modes[arm]=o
  out={k:row[k]for k in ['source','code','owner','T','rings','observed_mean_rail_arc_mm','observed_current_plane_axial_RMS_mm']};out.update({'true_source_opposite_midpoint_to_native_C_convention_error_mm':stats(np.linalg.norm(mid-native_C,axis=1)*1000),'native_C_only_41_sample_reference_floor':sampling_floor,'native_actual_independent_rail_sampling_floor_mm':resamp_floor,'methods':modes});rows.append(out);print(code,'A true',modes['A']['actual_true_native_C_shape_mm']['bidirectional'],'B',modes['B'].get('actual_true_native_C_shape_mm',modes['B']['abstain_reason']),'B observed trajectory',modes['B']['trajectory'],flush=True)
 complete=all(r['methods']['B']['complete41'] for r in rows);matched=[r for r in rows if r['methods']['B']['complete41']];eq={}
 def value(r,a,k):
  m=r['methods'][a]
  if k=='true_C_shape':return m['actual_true_native_C_shape_mm']['bidirectional']['RMS']
  return m['actual_true_native_guide_pairs'][k]['RMS']
 keys=['true_C_shape','native_paired_endpoint_error_mm','native_paired_midpoint_error_mm','native_paired_chord_width_error_mm','native_paired_chord_angle_error_deg','native_corresponding_ruled_chord_guide_sample_error_mm']
 for k in keys:eq[k]={a:float(np.mean([value(r,a,k)for r in matched]))if matched else None for a in 'AB'}
 g={'G1_source_same_common_41_anchors':True,'G2_all_four_complete_four_loops_unique_ordered':complete,'G3_equal_owner_true_C_RMS2mm_gain20pct_absolute025mm':False,'G4_each_true_C_p95le3mm_noninferior03mm':False,'G5_equal_owner_pair_RMS2mm_gain30pct_each_p95le5mm':False,'G6_each_chord_width_RMSle15mm_strip_p95le5mm_noninferior':False}
 if complete:
  a,b=[eq['true_C_shape'][x]for x in 'AB'];g['G3_equal_owner_true_C_RMS2mm_gain20pct_absolute025mm']=b<=2 and b<=.8*a and a-b>=.25
  def shape(r,a):return r['methods'][a]['actual_true_native_C_shape_mm']['bidirectional']['p95']
  def pm(r,a,k,j):return r['methods'][a]['actual_true_native_guide_pairs'][k][j]
  g['G4_each_true_C_p95le3mm_noninferior03mm']=all(shape(r,'B')<=3 and shape(r,'B')<=shape(r,'A')+.3 for r in rows)
  a,b=[eq['native_paired_endpoint_error_mm'][x]for x in 'AB'];g['G5_equal_owner_pair_RMS2mm_gain30pct_each_p95le5mm']=b<=2 and b<=.7*a and all(pm(r,'B','native_paired_endpoint_error_mm','p95')<=5 and pm(r,'B','native_paired_endpoint_error_mm','p95')<=pm(r,'A','native_paired_endpoint_error_mm','p95')+.5 for r in rows)
  g['G6_each_chord_width_RMSle15mm_strip_p95le5mm_noninferior']=all(pm(r,'B','native_paired_chord_width_error_mm','RMS')<=1.5 and pm(r,'B','native_paired_chord_width_error_mm','RMS')<=pm(r,'A','native_paired_chord_width_error_mm','RMS')+.25 and pm(r,'B','native_corresponding_ruled_chord_guide_sample_error_mm','p95')<=5 and pm(r,'B','native_corresponding_ruled_chord_guide_sample_error_mm','p95')<=pm(r,'A','native_corresponding_ruled_chord_guide_sample_error_mm','p95')+.5 for r in rows)
 res={'scope':'Actual selected real native opposite two known 3D rails, unknown original native C and paired row labels until frozen output, guide-only. True corresponding ruled chord guide not actual closed external skin.','qualification_sha256':sha(D/'qualification.json'),'prediction_freeze_sha256':sha(D/'prediction-freeze.sha256'),'targets':rows,'B_complete_targets':len(matched),'denominator_targets':len(rows),'equal_owner_matched_RMS':eq,'total_common_input_prediction_timing':{a:{u:sum(z['methods'][a]['actual_timing'][u]for z in rows)for u in ['cpu_s','wall_s']}for a in 'AB'},'gates':g,'passed':all(g.values()),'actual_evaluation_wall_s':time.monotonic()-tm};(D/'result-private.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n');print(json.dumps(res,indent=2),flush=True)
if __name__=='__main__':main()
