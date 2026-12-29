"""Only source topology/arc roster followed by six sparse native widths. No full target width evaluation."""
from native_profiles import *
import argparse,time
p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('out',type=Path);a=p.parse_args();D=a.out;D.mkdir(parents=True,exist_ok=True);st=time.monotonic()
meta={};packet=[];owners=[];obsprofiles=[]
for src in SOURCES:
 rows,sr=rings(a.root,src);eligible=sorted([r for r in rows if r['owner']not in EXCLUDE[src]],key=lambda r:(r['arc_m'],r['owner']));sr.update({'explicit_excluded_prior_targets':sorted(EXCLUDE[src]),'eligible_after_exclusion':len(eligible),'selected_rank':[]});meta[src]=sr
 if len(eligible)<4:continue
 ranks=[int(np.floor(q*(len(eligible)-1)))for q in [.10,.35,.65,.90]];assert len(set(ranks))==4;sr['selected_rank']=ranks
 for i in ranks:
  r=eligible[i];owners.append({'source':src,**info(r),'rank':i,'t':r['t'].tolist()})
# Freeze actual original roster/centroid arc before any target widths.
dump(D/'private-target-roster-before-width.json',owners);rh=sha(D/'private-target-roster-before-width.json')
for src in SOURCES:
 rows,_=rings(a.root,src);lookup={r['owner']:r for r in rows}
 for z in [z for z in owners if z['source']==src]:
  r=lookup[z['owner']];assert np.array_equal(r['t'],z['t'])
  idx=np.argmin(abs(r['t'][:,None]-FRACTIONS[None,:]),axis=0);w=widths(r,idx)
  hold=np.array([i for i in range(r['rings'])if i not in idx]);mx=w.max();root=root_label(w[0]/mx)if mx>0 else 'invalid'
  obsprofiles.append(w/mx if mx>0 else w)
  packet.append({'source':src,**info(r),'root_class_observed':root,'observed_rows':idx.tolist(),'held_rows':hold.tolist(),'arc_t_all':r['t'].tolist(),'observed_width_mm':w.tolist()})
g={'fresh_two_assets_each_four_targets':all(sum(z['source']==src for z in packet)==4 for src in SOURCES),'six_distinct_observed_each':all(len(set(z['observed_rows']))==6 for z in packet),'held_seven_each':all(len(z['held_rows'])>=7 for z in packet),'positive_finite_and_maxge4_observed':all(np.all(np.isfinite(z['observed_width_mm']))and np.min(z['observed_width_mm'])>0 and np.max(z['observed_width_mm'])>=4 for z in packet),'point_and_flared_observed':{'point','flared'}<=set(z['root_class_observed']for z in packet),'observed_variation_ge008':any(np.sqrt(np.mean((x-y)**2))>=.08 for i,x in enumerate(obsprofiles)for y in obsprofiles[i+1:])}
dump(D/'private-observations.json',packet)
rec={'actual_target_source_sha256':{x:SOURCES[x][1]for x in meta},'private_roster_pre_width_sha256':rh,'private_observations_sha256':sha(D/'private-observations.json'),'sources':meta,'targets':[{'source':z['source'],**{k:z[k]for k in ('owner','T','V','rings','rails','arc_m','root_class_observed')},'observed_count':len(z['observed_rows']),'held_count':len(z['held_rows']),'observed_max_width_mm':max(z['observed_width_mm'])}for z in packet],'gates':g,'qualified':all(g.values()),'actual_hidden_target_widths_evaluated':False,'elapsed_s':time.monotonic()-st}
dump(D/'qualification-receipt.json',rec);print(rec,flush=True)
