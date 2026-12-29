"""Read true native W and held source geometry only after A/B frozen; actual original face identities."""
from qualify import *
from physical import proper
from copy import deepcopy
def stats(a):
 a=np.asarray(a);return {'RMS':float(np.sqrt(np.mean(a*a))),'max':float(a.max())}
def main():
 start=time.monotonic();g=PosedGLB(SRC);gs={a:PosedGLB(D/f'private-{a}.glb')for a in 'AB'};z=np.load(D/'private-source-domain.npz');fit=np.load(D/'private-fitted-weights.npz');obs=np.load(D/'private-observed-design.npz');i,k,n,p=next(x for x in g.surfaces()if x[2]==OWNER);at=p['attributes'];orig=g.doc;RR=z['rep'];sel=z['selected'];ids=z['ids'];J=g.array(at['JOINTS_0']).astype(int);W=g.array(at['WEIGHTS_0']);lookup={int(v):k for k,v in enumerate(ids)}
 truth=np.zeros((len(RR),4))
 for j in range(4):
    for k0,v in enumerate(J[RR,j]):truth[k0,lookup[int(v)]]=W[RR[k0],j]
 truth/=truth.sum(1,keepdims=True);challenge=(fit['unconstrained']<0).any(1);assert len(RR)==500
 cust={};actual_w={};train_err={a:[]for a in 'AB'}
 for a,m in gs.items():
    dd=deepcopy(m.doc);mm=next(x for x in m.surfaces()if x[2]==OWNER)[3];new=m.array(mm['attributes']['WEIGHTS_0']);dd['meshes'][g.nodes[i]['mesh']]['primitives'][k]['attributes']['WEIGHTS_0']=at['WEIGHTS_0'];dd['buffers']=orig['buffers'];dd['bufferViews']=dd['bufferViews'][:len(orig['bufferViews'])];dd['accessors']=dd['accessors'][:len(orig['accessors'])]
    w=np.zeros_like(truth)
    for j in range(4):
       for k0,v in enumerate(J[RR,j]):w[k0,lookup[int(v)]]=new[RR[k0],j]
    w/=w.sum(1,keepdims=True);actual_w[a]=w
    index=np.searchsorted(z['group'],z['ix'][sel]);aw=np.zeros((int(sel.sum()),4));jj=J[sel]
    for k0 in range(len(jj)):
       for j0,v in enumerate(jj[k0]):aw[k0,lookup[int(v)]]=new[sel][k0,j0]
    aw/=aw.sum(1,keepdims=True)
    cust[a]={'original_doc_exact_except_appended_torso_weight_accessor':dd==orig,'original_binary_prefix_exact':m.file.bin[:len(g.file.bin)]==g.file.bin,'untouched_source_raw_weights_exact':bool(np.array_equal(new[~sel],W[~sel])),'all_source_native_J_exact':bool(np.array_equal(m.array(mm['attributes']['JOINTS_0']),J)),'selected_duplicate_group_effective_W_max':float(abs(aw-w[index]).max()),'actual_selected_weight_min':float(new[sel].min()),'actual_selected_weight_sum_max_residual':float(abs(new[sel].sum(1)-1).max()),'source_rest_world_max_mm':max(float(np.linalg.norm(x.points-y.points,axis=1).max()*1000)for x,y in zip(g.parts(),m.parts()))}
 for j,(c,ph)in enumerate(TRAIN):
    t=ph*g.clip_length(c)
    for a,m in gs.items():q=m.parts(only=[OWNER],clip=c,time=t)[0].points[RR];train_err[a].append(q-obs['Q'][:,j*3:j*3+3])
 train={a:{'all_observed_scalar_RMS_mm':float(np.sqrt(np.mean(np.asarray(train_err[a])**2))*1000),'challenge_observed_scalar_RMS_mm':float(np.sqrt(np.mean(np.asarray(train_err[a])[:,challenge]**2))*1000)if challenge.any()else None}for a in 'AB'}
 wtruth={a:{'actual_true_W_mean_L1':float(abs(w-truth).sum(1).mean()),'challenge_true_W_mean_L1':float(abs(w[challenge]-truth[challenge]).sum(1).mean())if challenge.any()else None}for a,w in actual_w.items()}
 rows=[];raw_err={a:[]for a in 'AB'};ch_err={a:[]for a in 'AB'};pair_ids=[];stock={a:[]for a in 'TAB'};roster=[]
 for c,ph in HELD:
    t=ph*g.clip_length(c);mods={'T':g,**gs};parts={a:{x.name:x for x in m.parts(clip=c,time=t)}for a,m in mods.items()};pp={a:proper(v)[0]for a,v in parts.items()};pa={a:{k:set(map(tuple,x))for k,x in r.items()}for a,r in pp.items()};keys=sorted(set().union(*(set(v)for v in pa.values())));rec={'clip':c,'phase':ph,'time':t,'arms':{}}
    pair_ids.append({'clip':c,'phase':ph,'pairs':{a:{k:[[int(i),int(j)]for i,j in sorted(x)]for k,x in pa[a].items()}for a in pa}})
    for a in 'AB':
       er=np.linalg.norm(parts[a][OWNER].points-parts['T'][OWNER].points,axis=1)*1000;raw_err[a].append(er[RR]);ch_err[a].append(er[RR][challenge]);non=float(er[~sel].max());other=max(float(np.linalg.norm(parts[a][k].points-parts['T'][k].points,axis=1).max()*1000)for k in parts[a]if k!=OWNER)
       comp={k:{'T':len(pa['T'].get(k,set())),'candidate':len(pa[a].get(k,set())),'novel':len(pa[a].get(k,set())-pa['T'].get(k,set())),'lost':len(pa['T'].get(k,set())-pa[a].get(k,set()))}for k in keys}
       rec['arms'][a]={'actual_source_physical_selected_RMS_mm':stats(er[RR]),'actual_source_challenge_RMS_mm':stats(er[RR][challenge])if challenge.any()else None,'outside_selected_source_torso_max_mm':non,'all_other_actual_parts_max_mm':other,'actual_source_relative_proper_counts':comp}
    for a in 'TAB':stock[a].append(parts[a][OWNER].points.astype('<f4'))
    roster.append({'clip':c,'phase':ph,'time':t,'label':f'{c} {ph:.2f}'})
    rows.append(rec);print(c,ph,[(a,rec['arms'][a]['actual_source_physical_selected_RMS_mm']['RMS'],sum(v['novel']for v in rec['arms'][a]['actual_source_relative_proper_counts'].values()))for a in 'AB'],flush=True)
    if time.monotonic()-start>70:raise RuntimeError('held evaluation timeout')
 agg={a:{'physical_source_selected_error_mm':stats(np.concatenate(raw_err[a])),'challenged_physical_source_error_mm':stats(np.concatenate(ch_err[a]))if challenge.any()else None,'novel_pair_occurrences':sum(sum(v['novel']for v in r['arms'][a]['actual_source_relative_proper_counts'].values())for r in rows),'lost_pair_occurrences':sum(sum(v['lost']for v in r['arms'][a]['actual_source_relative_proper_counts'].values())for r in rows)}for a in 'AB'}
 x,y=agg['A'],agg['B'];A=obs['A'];Q=obs['Q'];obj={a:np.sum((np.einsum('nki,ni->nk',A,w)-Q)**2,axis=1)for a,w in actual_w.items()};G={
 'G1_exact_native_source_custody_unaffected_rows_duplicate_weights':all(q['original_doc_exact_except_appended_torso_weight_accessor']and q['original_binary_prefix_exact']and q['untouched_source_raw_weights_exact']and q['all_source_native_J_exact']and q['selected_duplicate_group_effective_W_max']<=1e-7 and q['actual_selected_weight_min']>=0 and q['actual_selected_weight_sum_max_residual']<=2e-7 and q['source_rest_world_max_mm']<=1e-5 for q in cust.values()) and all(r['arms'][a]['outside_selected_source_torso_max_mm']<=1e-7 and r['arms'][a]['all_other_actual_parts_max_mm']<=1e-7 for r in rows for a in 'AB'),
 'G2_real_boundary_challenge_and_exact_objective_nonincrease':int(challenge.sum())>=5 and float(np.max(obj['B']-obj['A']))<=1e-12,
 'G3_B_meaningful_same_observation_challenge_gain':bool(challenge.any() and train['B']['challenge_observed_scalar_RMS_mm']<=.95*train['A']['challenge_observed_scalar_RMS_mm'] and train['A']['challenge_observed_scalar_RMS_mm']-train['B']['challenge_observed_scalar_RMS_mm']>=.002),
 'G4_B_actual_true_source_weight_shape_noninferiority':wtruth['B']['actual_true_W_mean_L1']<=.02 and wtruth['B']['actual_true_W_mean_L1']<=wtruth['A']['actual_true_W_mean_L1']+.001 and y['physical_source_selected_error_mm']['RMS']<=.5 and y['physical_source_selected_error_mm']['max']<=2 and all(r['arms']['B']['actual_source_physical_selected_RMS_mm']['RMS']<=r['arms']['A']['actual_source_physical_selected_RMS_mm']['RMS']+.05 for r in rows),
 'G5_B_true_held_challenge_pose_meaningful_gain':bool(challenge.any() and y['challenged_physical_source_error_mm']['RMS']<=.95*x['challenged_physical_source_error_mm']['RMS'] and x['challenged_physical_source_error_mm']['RMS']-y['challenged_physical_source_error_mm']['RMS']>=.005),
 'G6_B_zero_novel_actual_source_relative_proper':y['novel_pair_occurrences']==0}
 out={'scope':'known-four-bone source oracle support/transforms and real native rounded 3D observations; actual source true W hidden from fit; source actual native held source geometry and proper IDs independent after freeze; no automatic binding or detector','native_custody':cust,'actual_preclip_negative_challenge_rows':int(challenge.sum()),'actual_native_observed_fit':train,'actual_true_source_W_error':wtruth,'actual_native_held':rows,'actual_held_aggregate':agg,'gates_pre_live':G,'elapsed_s':time.monotonic()-start}
 (D/'evaluation.json').write_text(json.dumps(out,indent=2)+'\n');(D/'private-held-pair-identities.json').write_text(json.dumps(pair_ids,separators=(',',':'))+'\n');(D/'stock-roster.json').write_text(json.dumps(roster,indent=2)+'\n');np.savez_compressed(D/'private-stock-expect.npz',**{a:np.asarray(x)for a,x in stock.items()});print(json.dumps(G,indent=2))
if __name__=='__main__':main()
