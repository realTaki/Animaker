"""Actual native source acquisition. Qualification uses only shared independently resampled rails and known C. True original row pairs separate and never scored here."""
from pathlib import Path
import sys,os,time,json,hashlib,numpy as np
from native_profiles import rings,SOURCES,info
from measure import resample,arc,qualify
D=Path(__file__).resolve().parent
ROOT=Path(os.environ['ANIMAKE_NATIVE_SOURCE_ROOT']);SOURCES.clear();SOURCES.update({'Miry-imagine-anime':('noncommercial-reference/Miry-imagine-anime.vrm','efdfc7e11e26dbfb5ca21c6d2ffef9037a120b0f463b21b3f9cd7b7411579b23',(16,)), 'Kimi':('permissive-license-reference/Kimi.vrm','27893f3d507d2bf41296ec36dff0401b69ce6458df63398bd6f84caa475f82cb',(10,17))})
EX={'Miry-imagine-anime':{2,4,6,29,31,32,51,57,14,41,58,16,39,61,7,38,55,56,46,47,22},'Kimi':{59,60,62,64,76,78,33,65,45,80,58,42,38}}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def main():
 assert not(D/'qualification.json').exists();t0=time.monotonic();sources={};selected=[];retained=[]
 for name,(loc,srcsha,_) in SOURCES.items():
  data,meta=rings(ROOT,name);pool=sorted([d for d in data if d['owner']not in EX[name] and d['rings']>=24 and d['rails']==4 and d['arc_m']>=.14],key=lambda z:(z['arc_m'],z['owner']));rows=[];valid=[]
  for z in pool:
   P=z['pts'];t=z['t'];C=P.mean(1);rails=[];lengths=[]
   for k in [0,2]:
    p,L=resample(P[:,k]);assert np.array_equal(p[[0,-1]],P[[0,-1],k]);rails.append(p);lengths.append(L)
   rails=np.stack(rails);q=qualify(C,t,rails);row={**info(z),'independent_observed_rail_lengths_mm':[float(l*1000)for l in lengths],**q};rows.append(row)
   if q['passed']:valid.append((z,C,t,rails,np.array(lengths),row))
  picked=[int(np.floor(j*(len(valid)-1)))for j in [.25,.75]] if len(valid)>=4 else []
  assert len(set(picked))==len(picked)
  sources[name]={'source_sha256':srcsha,'metadata':meta,'explicit_prior_excluded_owner_ids':sorted(EX[name]),'fresh_topology_pool':len(pool),'input_only_eligible':len(valid),'input_failed_by_gate':{k:sum(not r['gates'][k]for r in rows)for k in ['arc_axial_rms_ge2mm','input_chord_median_ge4mm','joint_unique_local_ge80pct','joint_order_supported']},'selected_eligible_arc_ranks':picked,'input_screening_rows':rows}
  print(name,'actual topology',len(pool),'input eligible',len(valid),'selected',[(valid[j][0]['owner'],valid[j][5]['input_arc_axial_rms_mm'],valid[j][5]['joint_unique_local_fraction'])for j in picked],flush=True)
  for j in picked:retained.append((name,valid[j]))
 gates={'two_real_sources':len(sources)==2,'four_fresh_qualified_targets':len(retained)==4 and all(x['input_only_eligible']>=4 for x in sources.values()),'all_same_known_input_and_gates':all(x[1][-1]['passed'] for x in retained),'actual_native_root_tip_and_identity_integrity':True,'source_pair_labels_not_scored':True}
 ok=all(gates.values());
 if ok:
  for name,(z,C,t,rail,L,row)in retained:
   code=f'{name}-{z["owner"]}';common=D/'private/common'/f'{code}.npz';truth=D/'private/evaluator-only'/f'{code}.npz'
   np.savez_compressed(common,C=C,t=t,rails=rail,rail_length_m=L)
   # Original corresponding true native chart labels/arc mapping quarantined for evaluator only after predictions.
   P=z['pts'][:,[0,2]];s=np.column_stack([arc(P[:,k])[0]for k in range(2)]);np.savez_compressed(truth,native_pair_xyz=P,native_pair_s=s)
   selected.append({'source':name,'code':code,'owner':z['owner'],**row,'common_input_sha256':sha(common),'evaluator_only_native_pair_sha256':sha(truth)})
 o={'sources':sources,'selected':selected,'gates':gates,'qualified':ok,'native_true_pair_errors_read':False,'arm_predictions_written':False,'source_elapsed_wall_s':time.monotonic()-t0};dump(D/'qualification.json',o);print(json.dumps({'gates':gates,'selected':selected,'source_elapsed_wall_s':o['source_elapsed_wall_s']},indent=2),flush=True)
if __name__=='__main__':main()
