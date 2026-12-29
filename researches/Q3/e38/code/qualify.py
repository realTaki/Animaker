"""New narrow actual source cohort: topology/arc, six observed widths only, point-end screening."""
from native_profiles import *
import argparse,time
p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('out',type=Path);a=p.parse_args();D=a.out;D.mkdir(parents=True,exist_ok=True);st=time.monotonic()
meta={};roster=[];packet=[];screens=[]
for src in SOURCES:
 rows,sr=rings(a.root,src);eligible=sorted([r for r in rows if r['owner']not in EXCLUDE[src]],key=lambda r:(r['arc_m'],r['owner']));sr.update({'explicit_excluded_prior_targets':sorted(EXCLUDE[src]),'fresh_topology_after_exclusion':len(eligible)});meta[src]=sr
 for i,r in enumerate(eligible):roster.append({'source':src,**info(r),'topology_arc_rank':i,'t':r['t'].tolist()})
dump(D/'private-topology-roster-before-width.json',roster);rh=sha(D/'private-topology-roster-before-width.json')
for src in SOURCES:
 rows,_=rings(a.root,src);lookup={r['owner']:r for r in rows};qualified=[];reasons={}
 for z in [z for z in roster if z['source']==src]:
  r=lookup[z['owner']];assert np.array_equal(r['t'],z['t'])
  idx=np.argmin(abs(r['t'][:,None]-FRACTIONS[None,:]),axis=0);w=widths(r,idx)
  h=np.array([i for i in range(r['rings'])if i not in idx]);mx=float(w.max())
  g={'six_distinct_and_held_ge7':len(set(idx))==6 and len(h)>=7,'finite_positive':bool(np.isfinite(w).all() and np.min(w)>0),'observed_max_ge4':mx>=4,'observed_root_narrow_le008':w[0]/mx<=.08 if mx>0 else False,'observed_tip_narrow_le008':w[-1]/mx<=.08 if mx>0 else False}
  g={k:bool(v)for k,v in g.items()}
  for k,v in g.items():reasons[k]=reasons.get(k,0)+int(not v)
  ok=all(g.values());rec={'source':src,**info(r),'topology_arc_rank':z['topology_arc_rank'],'observed_rows':idx.tolist(),'held_rows':h.tolist(),'arc_t_all':r['t'].tolist(),'observed_width_mm':w.tolist(),'screen_gates':g,'screen_pass':ok}
  screens.append(rec)
  if ok:qualified.append(rec)
 sr=meta[src];sr['six_observed_screen_pass']=len(qualified);sr['failed_per_gate']=reasons;sr['selected_eligible_ranks']=[]
 if len(qualified)>=5:
  ranks=[int(np.floor(q*(len(qualified)-1)))for q in [.10,.35,.65,.90]];assert len(set(ranks))==4;sr['selected_eligible_ranks']=ranks
  for i in ranks:packet.append(qualified[i])
dump(D/'private-screen-only-observations.json',screens);dump(D/'private-selected-observations.json',packet)
profile=[np.asarray(q['observed_width_mm'])/max(q['observed_width_mm'])for q in packet]
g={'two_assets_each_ge5_eligible_observed':all(v['six_observed_screen_pass']>=5 for v in meta.values()),'four_targets_each_actual_asset':all(sum(z['source']==x for z in packet)==4 for x in SOURCES),'selected_all_input_gates':all(z['screen_pass']for z in packet),'selected_observed_profile_variation_ge008':any(np.sqrt(np.mean((x-y)**2))>=.08 for i,x in enumerate(profile)for y in profile[i+1:])}
rec={'actual_source_sha256':{src:SOURCES[src][1]for src in SOURCES},'private_roster_pre_width_sha256':rh,'private_screen_observations_sha256':sha(D/'private-screen-only-observations.json'),'private_selected_measured_packet_sha256':sha(D/'private-selected-observations.json'),'sources':meta,'selected':[{'source':z['source'],**{k:z[k]for k in ('owner','T','V','rings','rails','arc_m','topology_arc_rank')},'observed_count':len(z['observed_rows']),'held_count':len(z['held_rows']),'observed_max_width_mm':max(z['observed_width_mm']),'observed_root_fraction':z['observed_width_mm'][0]/max(z['observed_width_mm']),'observed_tip_fraction':z['observed_width_mm'][-1]/max(z['observed_width_mm'])}for z in packet],'actual_screened_candidate_count':len(screens),'screened_six_input_width_measurements':6*len(screens),'gates':g,'qualified':all(g.values()),'actual_hidden_target_widths_evaluated':False,'elapsed_s':time.monotonic()-st}
dump(D/'qualification-receipt.json',rec);print(rec,flush=True)
