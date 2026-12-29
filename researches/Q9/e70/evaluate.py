"""Read sealed A/B and actual original source target only after candidate freeze. Six sample states, no continuous claim."""
from scout import *
from physical import proper,dom
from scipy.spatial.transform import Rotation
from copy import deepcopy
from fit_export import NAME
def stat(x):return {'RMS':float(np.sqrt(np.mean(x*x))),'max':float(np.max(x))}
def main():
 g=PosedGLB(SRC);gs={a:PosedGLB(D/f'private-{a}.glb')for a in 'AB'};ids={n.get('name'):i for i,n in enumerate(g.nodes)};arm=[ids[x]for x in ('upperarm_l','lowerarm_l','hand_l')];orig=g.doc;fit=json.loads((D/'private-fit-output.json').read_text());sets={};cust={};t0=time.monotonic();expected={a+'_'+n.split('/')[0]:[]for a in 'TAB'for n in dom};roster=[];rows=[];ids_private=[]
 for a,m in gs.items():
    doc=deepcopy(m.doc);doc['buffers']=orig['buffers'];doc['bufferViews']=doc['bufferViews'][:len(orig['bufferViews'])];doc['accessors']=doc['accessors'][:len(orig['accessors'])];doc['animations']=doc['animations'][:len(orig['animations'])]
    cust[a]={'source_original_document_equal':doc==orig,'source_original_binary_prefix_equal':m.file.bin[:len(g.file.bin)]==g.file.bin,'actual_rest_delta_mm':max(float(np.linalg.norm(p.points-q.points,axis=1).max()*1000)for p,q in zip(m.parts(),g.parts()))}
    cc=m.clip(NAME);src=g.clip(CLIP);sourceref={(c['target']['node'],c['target']['path']):src['samplers'][c['sampler']]for c in src['channels']};cust[a]['common_50_nonarm_original_sampler_references_exact']=all(cc['samplers'][c['sampler']]==sourceref[c['target']['node'],c['target']['path']]for c in cc['channels']if c['target']['node']not in arm)
 for z in fit:
    tm=z['time'];names={'T':g,**gs};p={a:{x.name:x for x in m.parts(clip=CLIP if a=='T'else NAME,time=tm)}for a,m in names.items()};world={a:m.world(moved=m._at_time(CLIP if a=='T'else NAME,tm))for a,m in names.items()};ref=world['T'];r={'phase':z['phase'],'time':tm,'qualified_marker':z['qualified_marker'],'B_marker_residual_px':z['B_marker_residual_px'],'B_azimuth_delta_deg':z['B_azimuth_delta_deg'],'arms':{}}
    pp={a:proper(v)[0]for a,v in p.items()};pr={a:{k:set(map(tuple,x))for k,x in v.items()}for a,v in pp.items()};owners=sorted(set().union(*(set(x)for x in pr.values())))
    ids_private.append({'phase':z['phase'],'actual_source_and_candidate_proper_pair_ids':{a:{k:[[int(i),int(j)]for i,j in sorted(v)]for k,v in x.items()}for a,x in pr.items()}})
    for a in 'AB':
       w=world[a];delta=np.linalg.norm(w[arm[1]][:3,3]-ref[arm[1]][:3,3])*1000;wr=np.linalg.norm(w[arm[2]][:3,3]-ref[arm[2]][:3,3])*1000;ang=Rotation.from_matrix(w[arm[2]][:3,:3].T@ref[arm[2]][:3,:3]).magnitude()*180/np.pi
       aff=[];non=0.
       for n,part in p[a].items():
          er=np.linalg.norm(part.points-p['T'][n].points,axis=1)*1000
          if n in dom:mask=dom[n]['affected'];aff.extend(er[mask]);non=max(non,float(er[~mask].max()))
          else:non=max(non,float(er.max()))
       xx={k:{'source':len(pr['T'].get(k,set())),'candidate':len(pr[a].get(k,set())),'novel':len(pr[a].get(k,set())-pr['T'].get(k,set())),'lost':len(pr['T'].get(k,set())-pr[a].get(k,set()))}for k in owners}
       r['arms'][a]={'actual_elbow_world_error_mm':float(delta),'actual_wrist_world_error_mm':float(wr),'actual_wrist_orientation_error_deg':float(ang),'all_other_node_world_matrix_max_abs':max(float(abs(w[i]-ref[i]).max())for i in range(len(w))if i not in arm),'affected_world_error_mm':stat(np.array(aff)),'unaffected_native_world_max_mm':non,'actual_source_relative_proper_by_owner':xx}
    rows.append(r)
    for a in 'TAB':
      for n in dom:expected[a+'_'+n.split('/')[0]].append(p[a][n].points.astype('<f4'))
    center=ref[arm[1]][:3,3];roster.append({'phase':z['phase'],'time':tm,'label':f"{z['phase']:.2f}",'center':center.tolist()})
    print(z['phase'],z['qualified_marker'],[(a,r['arms'][a]['actual_elbow_world_error_mm'],r['arms'][a]['affected_world_error_mm']['RMS'],sum(x['novel']for x in r['arms'][a]['actual_source_relative_proper_by_owner'].values()))for a in 'AB'],time.monotonic()-t0,flush=True)
    (D/'partial-held.json').write_text(json.dumps(rows,indent=2)+'\n')
    if time.monotonic()-t0>150:raise RuntimeError('held CPU cap')
 ag={a:{'elbow_RMS_mm':float(np.sqrt(np.mean([r['arms'][a]['actual_elbow_world_error_mm']**2 for r in rows]))),'affected_RMS_mm':float(np.sqrt(np.mean([r['arms'][a]['affected_world_error_mm']['RMS']**2 for r in rows]))),'max_affected_mm':max(r['arms'][a]['affected_world_error_mm']['max']for r in rows),'novel_pair_occurrences':sum(sum(x['novel']for x in r['arms'][a]['actual_source_relative_proper_by_owner'].values())for r in rows),'lost_pair_occurrences':sum(sum(x['lost']for x in r['arms'][a]['actual_source_relative_proper_by_owner'].values())for r in rows)}for a in 'AB'}
 a,b=ag['A'],ag['B'];qual=sum(r['qualified_marker']for r in rows);gates={
 'G1_exact_original_native_custody_and_wrist_nonarm':all(x['source_original_document_equal']and x['source_original_binary_prefix_equal']and x['actual_rest_delta_mm']==0 and x['common_50_nonarm_original_sampler_references_exact']for x in cust.values()) and all(r['arms'][a]['actual_wrist_world_error_mm']<=.05 and r['arms'][a]['actual_wrist_orientation_error_deg']<=.05 and r['arms'][a]['all_other_node_world_matrix_max_abs']<=1e-5 and r['arms'][a]['unaffected_native_world_max_mm']<=.05 for r in rows for a in 'AB'),
 'G2_qualified_one_visible_observation_and_projection':qual>=5 and all((r['B_marker_residual_px']is not None and r['B_marker_residual_px']<=1)if r['qualified_marker']else r['B_azimuth_delta_deg']==0 for r in rows),
 'G3_B_actual_elbow_error_mean_gain':b['elbow_RMS_mm']<=.5*a['elbow_RMS_mm'] and a['elbow_RMS_mm']-b['elbow_RMS_mm']>=5 and all(r['arms']['B']['actual_elbow_world_error_mm']<=r['arms']['A']['actual_elbow_world_error_mm']+1 for r in rows),
 'G4_B_actual_affected_source_native_shape':b['affected_RMS_mm']<=2 and b['max_affected_mm']<=8 and all(r['arms']['B']['affected_world_error_mm']['RMS']<=r['arms']['A']['affected_world_error_mm']['RMS']+.5 for r in rows),
 'G5_B_zero_novel_source_relative_proper_all_context':b['novel_pair_occurrences']==0,
 }
 out={'scope':'six actual held observed partial source pose states; no continuous animation or automatic feature detection; same source neutral/native geometry and known oracle wrist+roll controls; ground truth real original author elbow only evaluator','native_source_custody':cust,'qualified_B_state_count':qual,'aggregate':ag,'gates_pre_live':gates,'rows':rows,'elapsed_s':time.monotonic()-t0}
 (D/'evaluation.json').write_text(json.dumps(out,indent=2)+'\n');(D/'private-exact-held-pairs.json').write_text(json.dumps(ids_private,separators=(',',':'))+'\n');(D/'stock-roster.json').write_text(json.dumps(roster,indent=2)+'\n');np.savez_compressed(D/'private-stock-expected.npz',**{k:np.asarray(v)for k,v in expected.items()});print(gates,flush=True)
if __name__=='__main__':main()
