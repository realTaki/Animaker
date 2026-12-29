"""Independent actual held evaluator. Never imported by A/B fitter; truth obtained after candidate freeze."""
from final_features import *
from physical_native import Physical
import base64
t0=time.monotonic()
a=js(D/'held-candidates.json');f=js(D/'held-source-qualification.json')
assert H(D/'held-candidates.json')==js(D/'candidate-output-freeze.json')['candidate_sha256']
assert f['qualified'] and H(D/'held-measurements.json')==a['held_measurement_sha256']
assert H(D/'evaluation-private/held-truth.json')==f['held_truth_sha256']
truth=js(D/'evaluation-private/held-truth.json')['cases']
n=Native();phys=Physical(n);src_pre=js(D/'source-physical-preflight.json');assert src_pre['qualified']
assert src_pre['context_original_triangles']==len(phys.F)
cand={r['id']:r for r in a['rows']};assert set(cand)=={r['id']for r in truth}
assert H(D/'source.glb')==SOURCE_SHA
stock_mesh=[];stock_slices=[]
for j,(node,k,name,prim) in enumerate(n.m.surfaces()):
 lo,hi=n.vertex_ends[j:j+2];ids=np.flatnonzero(n.changed[lo:hi])
 if not len(ids):continue
 ids=np.unique(np.r_[ids,0,hi-lo-1]).astype(int);mi=n.m.nodes[node]['mesh']
 stock_mesh.append({'mesh':mi,'ids':ids.tolist(),'vertexCount':int(hi-lo),'triangleCount':len(n.m.triangles(name,prim))})
 stock_slices.append((mi,lo+ids))
def strow(id,arm,co,P,clip=None,time_=None,board=False,label=''):
 return {'id':id,'arm':arm,'clip':clip,'time':time_,'morphs':{} if clip else dict(zip(CONTROLS,np.asarray(co).tolist())),'expected':{str(i):base64.b64encode(P[idx].astype('<f4').tobytes()).decode()for i,idx in stock_slices},'renderYaws':[0,-35,65]if board else[0],'board':board,'label':label}
stock=[strow('neutral','T',np.zeros(4),n.P,board=False,label='neutral')]
records=[];memo={}
def pairs(P):
 h=array_sha(P)
 if h not in memo:memo[h]=(phys.exact(P),phys.degenerate(P))
 return memo[h]
def pairsha(s):return array_sha(np.asarray(sorted(s),dtype=np.int64).reshape(-1,2))
def masks(P):
 return [n.render(None,y,actual=P)[:2]for y in YAW[2:]]
def localview(src,c):
 out=[]
 for yaw,(z,depth),(a,dep)in zip(YAW[2:],src,c):
  ok=(z>=1)&(z<=12);test=(a>=1)&(a<=12)
  same=ok&test&(z==a);non=int(ok.sum()+test.sum()-same.sum())
  iou=float(same.sum()/non) if non else 0.
  common=float(np.abs(depth[same]-dep[same]).mean()*1000) if same.any()else None
  out.append({'yaw':yaw,'local_semantic_micro_IoU':iou,'common_same_owner_depth_MAE_mm':common,'true_local_pixels':int(ok.sum()),'candidate_local_pixels':int(test.sum()),'common_same_owner_pixels':int(same.sum())})
 return out
for z in truth:
 id=z['id'];c=np.asarray(z['source_coeff']);P,_=n.read_actual(z['clip'],z['time_s']);assert array_sha(P)==z['source_P_sha256']
 src_cache_err=float(np.abs(P-n.points(c)).max());assert src_cache_err<=1e-9
 tr,de=pairs(P);truth_views=masks(P);active=np.linalg.norm(P-n.P,axis=1)>.00005
 board=abs(z['fraction']-.431)<1e-9
 stock.append(strow(id,'T',c,P,z['clip'],z['time_s'],board,z['clip']))
 row={'id':id,'actual_source_clip':z['clip'],'actual_source_fraction':z['fraction'],'actual_source_coeff':c.tolist(),'actual_source_active_points':int(active.sum()),'actual_source_inherited_strict':len(tr),'actual_source_inherited_degenerate':len(de),'source_strict_pair_roster_sha256':pairsha(tr),'source_cache_max_m':src_cache_err,'arms':{}}
 for arm in ('A','B'):
  u=np.asarray(cand[id][arm]['coeff']);assert np.all((u>=0)&(u<=1))
  part=n.m.parts(morphs=dict(zip(CONTROLS,u)));assert [p.name for p in part]==n.part_names
  Q,F,_=join(part);assert np.array_equal(F,n.F)
  native_cache_err=float(abs(Q-n.points(u)).max());assert native_cache_err<=1e-9
  q,deg=pairs(Q);views=localview(truth_views,masks(Q));err=np.linalg.norm(Q-P,axis=1)*1000;coerr=abs(u-c)
  cv=coerr[c>.05];inactive=u[c<=.05]
  row['arms'][arm]={'coeff':u.tolist(),'all_coeff_MAE':float(coerr.mean()),'active_coeff_MAE':float(cv.mean())if len(cv)else None,'inactive_coeff_max':float(inactive.max())if len(inactive)else 0.,'selected_native_RMS_mm':float(np.sqrt(np.mean(err[n.changed]**2))),'source_moved_native_RMS_mm':float(np.sqrt(np.mean(err[active]**2)))if active.any()else None,'selected_native_p95_mm':float(np.percentile(err[n.changed],95)),'view_metrics':views,'candidate_strict':len(q),'source_relative_novel_strict':len(q-tr),'source_relative_lost_strict':len(tr-q),'candidate_pair_roster_sha256':pairsha(q),'novel_pair_roster_sha256':pairsha(q-tr),'candidate_degenerate':len(deg),'source_relative_novel_degenerate':len(deg-de),'nonselected_P_exact':bool(np.array_equal(Q[~n.changed],P[~n.changed])),'native_direct_cache_max_m':native_cache_err,'native_topology_exact':True,'ordinary_source_GLTF_asset_unchanged':True}
  stock.append(strow(id,arm,u,Q,board=board,label=z['clip']))
 records.append(row);print(id,z['clip'],{arm:(row['arms'][arm]['all_coeff_MAE'],row['arms'][arm]['source_relative_novel_strict'])for arm in ('A','B')},flush=True)
# CPU receipt independent scientific gates; stock contributes final additional gate.
def mean(xs):return float(np.mean(xs))if xs else None
def mx(xs):return max(xs)if xs else None
def arm_gate(rr):
 vals=[v for v in rr if v['source_moved_native_RMS_mm']is not None]
 a={'coeff_MAE':mean([v['all_coeff_MAE']for v in rr]),'active_coeff_MAE':mean([v['active_coeff_MAE']for v in rr if v['active_coeff_MAE']is not None]),'inactive_max':mx([v['inactive_coeff_max']for v in rr]),'selected_RMS_worst':mx([v['selected_native_RMS_mm']for v in rr]),'source_moved_RMS_worst':mx([v['source_moved_native_RMS_mm']for v in vals]),'selected_p95_worst':mx([v['selected_native_p95_mm']for v in rr]),'local_IoU_min':min(q['local_semantic_micro_IoU'] for v in rr for q in v['view_metrics']),'local_depth_worst':mx([q['common_same_owner_depth_MAE_mm']for v in rr for q in v['view_metrics']if q['common_same_owner_depth_MAE_mm'] is not None]),'novel_strict_occurrences':sum(v['source_relative_novel_strict']for v in rr),'novel_degenerate_occurrences':sum(v['source_relative_novel_degenerate']for v in rr)}
 gates={'coeff':a['coeff_MAE']<=.10 and a['active_coeff_MAE'] is not None and a['active_coeff_MAE']<=.15 and a['inactive_max']<=.10,'geometry':a['selected_RMS_worst']<=.75 and a['source_moved_RMS_worst']is not None and a['source_moved_RMS_worst']<=1.0 and a['selected_p95_worst']<=2.,'actual_held_visibility_depth':a['local_IoU_min']>=.95 and all(q['common_same_owner_depth_MAE_mm']is not None for v in rr for q in v['view_metrics']) and a['local_depth_worst']<=1.,'source_relative_physical':a['novel_strict_occurrences']==0 and a['novel_degenerate_occurrences']==0,'native_custody':all(v['nonselected_P_exact']and v['native_topology_exact']and v['ordinary_source_GLTF_asset_unchanged']for v in rr)}
 return {**a,'gates':gates}
clip_stats={}
for cl in HELD:
 q=[r for r in records if r['actual_source_clip']==cl];assert len(q)==6
 x=arm_gate([r['arms']['A']for r in q]);y=arm_gate([r['arms']['B']for r in q])
 # Candidate per-clip actual primary gates independent from relative.
 relative={'coeff_noninferior':y['coeff_MAE']<=x['coeff_MAE']+.02,'selected_RMS_noninferior':y['selected_RMS_worst']<=x['selected_RMS_worst']+.10,'held_IoU_noninferior':y['local_IoU_min']>=x['local_IoU_min']-.01,'held_depth_noninferior':x['local_depth_worst']is not None and y['local_depth_worst']is not None and y['local_depth_worst']<=x['local_depth_worst']+.10}
 clip_stats[cl]={'A':x,'B':y,'relative':relative}
times={}
for arm in ('A','B'):
 inv=np.array([cand[t['id']][arm]['inverse_s']for t in truth]);shared=np.array([t['shared_mask_render_s']+t['shared_feature_s']for t in truth])
 times[arm]={'median_inverse_s':float(np.median(inv)),'median_same_source_measurement_plus_inverse_s':float(np.median(inv+shared)),'actual_render_calls':sum(cand[t['id']][arm]['native_render_view_calls']for t in truth)}
ta,tb=times['A'],times['B'];delta=ta['median_same_source_measurement_plus_inverse_s']-tb['median_same_source_measurement_plus_inverse_s']
train_s=js(D/'calibration-freeze.json')['B_train_s'];breakeven=int(np.ceil(train_s/delta)) if delta>0 else None
speed={'inverse_ratio_B_over_A':tb['median_inverse_s']/ta['median_inverse_s'],'shared_measured_source_plus_inverse_ratio_B_over_A':tb['median_same_source_measurement_plus_inverse_s']/ta['median_same_source_measurement_plus_inverse_s'],'offline_B_train_s':train_s,'additional_B_train_break_even_queries':breakeven,'gates':{'inverse_speed':tb['median_inverse_s']<=.2*ta['median_inverse_s'],'shared_measurement_plus_inverse_speed':tb['median_same_source_measurement_plus_inverse_s']<=.8*ta['median_same_source_measurement_plus_inverse_s'],'break_even':breakeven is not None and breakeven<=20}}
result={'scope':'Independent native evaluator after blind candidate freeze. Source actual original author weights/time and actual full native P, fixed original topology, only four named controls. Same original geometry and standard decoder, no source edit, no automatic image interpretation or identity learning.','actual_candidate_freeze_sha256':H(D/'held-candidates.json'),'actual_private_truth_sha256':H(D/'evaluation-private/held-truth.json'),'actual_source_sha256':H(D/'source.glb'),'actual_records':records,'actual_per_clip':clip_stats,'times':times,'speed':speed,'actual_unique_physical_queries':len(memo),'actual_wall_s':time.monotonic()-t0}
# Persist actual numeric scientific result before presentation or stock renderer.
write(D/'actual-native-result.json',result)
write(D/'evaluation-private/stock-expected.json',{'source_sha256':SOURCE_SHA,'center':CENTER,'span':SPAN,'meshes':stock_mesh,'states':stock})
print('native evaluator result',H(D/'actual-native-result.json'),'stock_expected',H(D/'evaluation-private/stock-expected.json'),flush=True)
