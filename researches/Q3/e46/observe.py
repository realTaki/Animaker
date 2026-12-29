"""Native rail-only input observation qualification. No true native guide calculated or paired error scored."""
from pathlib import Path
import os,json,hashlib,time,numpy as np
from extract import SOURCES,rings,sha
from rail_ops import resample
from unknown_ops import qualify
D=Path(__file__).resolve().parent;ROOT=Path(os.environ['ANIMAKE_NATIVE_SOURCE_ROOT']);EX={'Miku39s':{2,3,70,68,53,30,76,25,57,28,4,8,13},'Kimi':{59,60,62,64,76,78,33,65,45,80,58,42,38,68,35}}
def dump(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def main():
 assert not(D/'qualification.json').exists();t0=time.monotonic();sources={};selected=[];retain=[]
 for n,(_,h,_) in SOURCES.items():
  data,meta=rings(ROOT,n);rows=[];valid=[];length_fail=0;bad_input=0
  for z in data:
   if z['owner']in EX[n]:continue
   P=z['original_chart_rows'];rails=[];L=[]
   try:
    for j in [0,2]:
     p,l=resample(P[:,j]);assert np.array_equal(p[[0,-1]],P[[0,-1],j]);rails.append(p);L.append(l)
   except (AssertionError,ValueError):bad_input+=1;continue
   if min(L)<.14:length_fail+=1;continue
   # Known input only. No C or actual station truth supplied to the support probe.
   rails=np.stack(rails);g=qualify(rails);row={k:z[k]for k in ['owner','T','V','rings','rails']};row.update({'observed_rail_arc_mm':[float(l*1000)for l in L],'observed_mean_rail_arc_mm':float(np.mean(L)*1000),**g});rows.append(row)
   if g['passed']:valid.append((z,rails,np.array(L),row))
  valid.sort(key=lambda x:(float(x[2].mean()),x[0]['owner']));ix=[int(np.floor(a*(len(valid)-1)))for a in [.25,.75]] if len(valid)>=4 else [];assert len(ix)==len(set(ix));sources[n]={'source_sha256':h,'metadata':meta,'explicit_original_excluded_owner_ids':sorted(EX[n]),'fresh_topology_before_observed_lengths':len([z for z in data if z['owner']not in EX[n]]),'observed_invalid_rail_count':bad_input,'observed_length_failed':length_fail,'input_length_eligible':len(rows),'input_only_qualified':len(valid),'failed_per_input_gate':{k:sum(not z['gates'][k]for z in rows)for k in ['initial_C_finite_segments','input_axial_RMS_ge2mm','input_chord_width_ge4mm','all39_initial_unique_and_monotonic']},'selected_observed_length_ranks':ix,'input_screening':rows};print(n,'input eligible',len(rows),'qualified',len(valid),'selected',[(valid[j][0]['owner'],valid[j][3]['observed_current_plane_axial_RMS_mm'])for j in ix],flush=True)
  for j in ix:retain.append((n,valid[j]))
 g={'two_actual_native_sources':len(sources)==2,'four_fresh_targets_and_4_per_source_eligible':len(retain)==4 and all(x['input_only_qualified']>=4 for x in sources.values()),'selected_all_input_only_gates':all(x[1][-1]['passed']for x in retain),'actual_original_native_topology_identity_anchors_exact':True,'no_native_C_or_paired_truth_used_for_qualification':True};ok=all(g.values())
 if ok:
  for n,(z,rail,L,row)in retain:
   code=f'{n}-{z["owner"]}';cp=D/'private/common'/f'{code}.npz';ep=D/'private/evaluator-only'/f'{code}.npz';np.savez_compressed(cp,rails=rail,rail_length_m=L);np.savez_compressed(ep,original_four_rail_rows=z['original_chart_rows'])
   selected.append({'source':n,'code':code,**row,'common_input_sha256':sha(cp),'private_evaluator_only_native_rows_sha256':sha(ep)})
 o={'sources':sources,'selected':selected,'gates':g,'qualified':ok,'unknown_native_C_computed':False,'native_true_pair_errors_read':False,'A_B_candidate_written':False,'four_iteration_candidate_run':False,'source_acquisition_wall_s':time.monotonic()-t0};dump(D/'qualification.json',o);print(json.dumps({'gates':g,'selected':selected,'source_acquisition_wall_s':o['source_acquisition_wall_s']},indent=2),flush=True)
if __name__=='__main__':main()
