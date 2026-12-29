"""Read sealed A/B and actual original source target only after candidate freeze. Six sample states, no continuous claim."""
from qualify_interval import *
from physical import proper,dom
from scipy.spatial.transform import Rotation
from copy import deepcopy
from candidate_fit import NAME
def stat(x):return {'RMS':float(np.sqrt(np.mean(x*x))),'max':float(np.max(x))}
def main():
 g=PosedGLB(SRC);gs={a:PosedGLB(D/f'private-{a}.glb')for a in 'AB'};ids={n.get('name'):i for i,n in enumerate(g.nodes)};arm=[ids[x]for x in ('upperarm_l','lowerarm_l','hand_l')];orig=g.doc;fit=json.loads((D/'candidate-search.json').read_text())['rows']; obs=json.loads((D/'private-held-controls.json').read_text())['rows']; cam=Camera((.22,1.17,.09),.85,180,15,size=(640,640));sets={};cust={};t0=time.monotonic();expected={a+'_'+n.split('/')[0]:[]for a in 'TAB'for n in dom};roster=[];rows=[];ids_private=[]
 for a,m in gs.items():
    doc=deepcopy(m.doc);doc['buffers']=orig['buffers'];doc['bufferViews']=doc['bufferViews'][:len(orig['bufferViews'])];doc['accessors']=doc['accessors'][:len(orig['accessors'])];doc['animations']=doc['animations'][:len(orig['animations'])]
    cust[a]={'source_original_document_equal':doc==orig,'source_original_binary_prefix_equal':m.file.bin[:len(g.file.bin)]==g.file.bin,'actual_rest_delta_mm':max(float(np.linalg.norm(p.points-q.points,axis=1).max()*1000)for p,q in zip(m.parts(),g.parts()))}
    cc=m.clip(NAME);src=g.clip(CLIP);sourceref={(c['target']['node'],c['target']['path']):src['samplers'][c['sampler']]for c in src['channels']};cust[a]['common_50_nonarm_original_sampler_references_exact']=all(cc['samplers'][c['sampler']]==sourceref[c['target']['node'],c['target']['path']]for c in cc['channels']if c['target']['node']not in arm)
 for z,ob in zip(fit,obs):
    tm=z['time'];names={'T':g,**gs};p={a:{x.name:x for x in m.parts(clip=CLIP if a=='T'else NAME,time=tm)}for a,m in names.items()};world={a:m.world(moved=m._at_time(CLIP if a=='T'else NAME,tm))for a,m in names.items()};ref=world['T'];r={'phase':z['phase'],'time':tm,'qualified_marker':z['qualified'],'observation_pixel':ob['observed_rounded_pixel_center_xy'],'B_azimuth_delta_deg':float(np.degrees(z['B_angle_rad']-z['A_angle_rad'])),'arms':{}}
    pp={a:proper(v)[0]for a,v in p.items()};pr={a:{k:set(map(tuple,x))for k,x in v.items()}for a,v in pp.items()};owners=sorted(set().union(*(set(x)for x in pr.values())))
    ids_private.append({'phase':z['phase'],'actual_source_and_candidate_proper_pair_ids':{a:{k:[[int(i),int(j)]for i,j in sorted(v)]for k,v in x.items()}for a,x in pr.items()}})
    for a in 'AB':
       w=world[a];delta=np.linalg.norm(w[arm[1]][:3,3]-ref[arm[1]][:3,3])*1000;wr=np.linalg.norm(w[arm[2]][:3,3]-ref[arm[2]][:3,3])*1000;ang=Rotation.from_matrix(w[arm[2]][:3,:3].T@ref[arm[2]][:3,:3]).magnitude()*180/np.pi
       aff=[];non=0.
       for n,part in p[a].items():
          er=np.linalg.norm(part.points-p['T'][n].points,axis=1)*1000
          if n in dom:mask=dom[n]['affected'];aff.extend(er[mask]);non=max(non,float(er[~mask].max()))
          else:non=max(non,float(er.max()))
       xy=cam(p[a]['Coat/0'].points[30244][None])[0,:2];pixel_ok=bool((np.abs(xy-np.asarray(ob['observed_rounded_pixel_center_xy']))<=.5+1e-8).all())if z['qualified'] else None;actual_count=sum(len(v)for v in pr[a].values());selected=z['options'][z[a+'_option_index']]if z['qualified']else None;expected_count=selected['actual_candidate_only_total_proper']if selected else None
       xx={k:{'source':len(pr['T'].get(k,set())),'candidate':len(pr[a].get(k,set())),'novel':len(pr[a].get(k,set())-pr['T'].get(k,set())),'lost':len(pr['T'].get(k,set())-pr[a].get(k,set()))}for k in owners}
       r['arms'][a]={'actual_elbow_world_error_mm':float(delta),'actual_wrist_world_error_mm':float(wr),'actual_wrist_orientation_error_deg':float(ang),'all_other_node_world_matrix_max_abs':max(float(abs(w[i]-ref[i]).max())for i in range(len(w))if i not in arm),'affected_world_error_mm':stat(np.array(aff)),'unaffected_native_world_max_mm':non,'actual_source_relative_proper_by_owner':xx,'actual_native_marker_xy':xy.tolist(),'actual_native_still_inside_observed_pixel':pixel_ok,'actual_native_total_candidate_proper':actual_count,'candidate_only_preselection_total_proper':expected_count,'candidate_count_exact_replay':actual_count==expected_count if selected else None}
    rows.append(r)
    for a in 'TAB':
      for n in dom:expected[a+'_'+n.split('/')[0]].append(p[a][n].points.astype('<f4'))
    center=ref[arm[1]][:3,3];roster.append({'phase':z['phase'],'time':tm,'label':f"{z['phase']:.2f}",'center':center.tolist()})
    print(z['phase'],z['qualified_marker'],[(a,r['arms'][a]['actual_elbow_world_error_mm'],r['arms'][a]['affected_world_error_mm']['RMS'],sum(x['novel']for x in r['arms'][a]['actual_source_relative_proper_by_owner'].values()))for a in 'AB'],time.monotonic()-t0,flush=True)
    (D/'partial-held.json').write_text(json.dumps(rows,indent=2)+'\n')
    if time.monotonic()-t0>100:raise RuntimeError('held CPU cap')
 ag={a:{'elbow_RMS_mm':float(np.sqrt(np.mean([r['arms'][a]['actual_elbow_world_error_mm']**2 for r in rows]))),'affected_RMS_mm':float(np.sqrt(np.mean([r['arms'][a]['affected_world_error_mm']['RMS']**2 for r in rows]))),'max_affected_mm':max(r['arms'][a]['affected_world_error_mm']['max']for r in rows),'novel_pair_occurrences':sum(sum(x['novel']for x in r['arms'][a]['actual_source_relative_proper_by_owner'].values())for r in rows),'lost_pair_occurrences':sum(sum(x['lost']for x in r['arms'][a]['actual_source_relative_proper_by_owner'].values())for r in rows)}for a in 'AB'}
 a,b=ag['A'],ag['B'];qual=sum(r['qualified_marker']for r in rows);gates={
 'G1_exact_original_native_custody_and_wrist_nonarm':all(x['source_original_document_equal']and x['source_original_binary_prefix_equal']and x['actual_rest_delta_mm']==0 and x['common_50_nonarm_original_sampler_references_exact']for x in cust.values()) and all(r['arms'][a]['actual_wrist_world_error_mm']<=.05 and r['arms'][a]['actual_wrist_orientation_error_deg']<=.05 and r['arms'][a]['all_other_node_world_matrix_max_abs']<=1e-5 and r['arms'][a]['unaffected_native_world_max_mm']<=.05 for r in rows for a in 'AB'),
 'G2_qualified_one_visible_observation_and_projection':qual>=5 and all((r['arms']['A']['actual_native_still_inside_observed_pixel'] and r['arms']['B']['actual_native_still_inside_observed_pixel'])if r['qualified_marker']else r['B_azimuth_delta_deg']==0 for r in rows),
 'G3_B_candidate_only_proxy_improves_and_native_replay_exact':all(r['arms'][a]['candidate_count_exact_replay']for r in rows for a in 'AB' if r['qualified_marker']) and sum(r['arms']['B']['actual_native_total_candidate_proper']for r in rows)<=.9995*sum(r['arms']['A']['actual_native_total_candidate_proper']for r in rows) and sum(r['arms']['A']['actual_native_total_candidate_proper']-r['arms']['B']['actual_native_total_candidate_proper']for r in rows)>=5,
 'G4_B_original_source_shape_noninferiority':b['affected_RMS_mm']<=a['affected_RMS_mm']+.15 and b['max_affected_mm']<=a['max_affected_mm']+.5 and b['affected_RMS_mm']<=2 and b['max_affected_mm']<=8 and b['elbow_RMS_mm']<=a['elbow_RMS_mm']+.25 and all(r['arms']['B']['affected_world_error_mm']['RMS']<=r['arms']['A']['affected_world_error_mm']['RMS']+.25 for r in rows),
 'G5_B_zero_novel_source_relative_proper_all_context':b['novel_pair_occurrences']==0,
 'G6_B_source_relative_novel_pair_gain':b['novel_pair_occurrences']<=.8*a['novel_pair_occurrences'] and a['novel_pair_occurrences']-b['novel_pair_occurrences']>=5,
 }
 out={'scope':'fresh six actual held observed partial states, both true pixel-constrained; B candidate-only exact proper count search; actual source true held elbow/shape/contact evaluator-only; no continuous or synthetic model/detector claim','native_source_custody':cust,'qualified_B_state_count':qual,'aggregate':ag,'gates_pre_live':gates,'rows':rows,'elapsed_s':time.monotonic()-t0}
 (D/'evaluation.json').write_text(json.dumps(out,indent=2)+'\n');(D/'private-exact-held-pairs.json').write_text(json.dumps(ids_private,separators=(',',':'))+'\n');(D/'stock-roster.json').write_text(json.dumps(roster,indent=2)+'\n');np.savez_compressed(D/'private-stock-expected.npz',**{k:np.asarray(v)for k,v in expected.items()});print(gates,flush=True)
if __name__=='__main__':main()
