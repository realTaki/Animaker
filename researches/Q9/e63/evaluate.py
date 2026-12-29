"""Actual native transition clip evaluation, source-relative contact proxies only."""
from pathlib import Path
import sys,json,time
from collections import defaultdict,Counter
import numpy as np
D=Path(__file__).resolve().parent;C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB
from physical import proper
from transition_spec import DURATION,KEYS,WALK,RUN,starts,source_times,smooth,run_phase,clipname,q
src=PosedGLB(C/'dist/pilot/anime-pilot-quad.glb');g={a:PosedGLB(D/f'private-{a}.glb')for a in 'AB'};d=np.load(D/'private-sole-domain-corrected.npz');first=d['first'];v=[first[d[s+'_sole_weld_ids']]for s in 'lr'];assert len(v[0])==len(v[1])==239
floor=q['source_floor_proxy_mm'];thr=floor+5.;vw,vr=[np.asarray(q['actual_source_clips'][k]['source_virtual_conveyor_XZ_mm_s'])for k in ['Walk_Loop','Run_Loop']]
dense=np.linspace(0,DURATION,49);h=float(dense[1]-dense[0]);times=[0.,float(DURATION/2),DURATION];fd=1e-4
def leg(m,c,t):return m.parts(only=['Legs/0'],clip=c,time=float(t))[0].points
def sole(m,c,t):
 p=leg(m,c,t);return np.stack([p[k]for k in v])*1000
def source_sole(arm,i,t):
 w,r=source_times(arm,i,float(t));return sole(src,'Walk_Loop',w),sole(src,'Run_Loop',r)
def allparts(m,c,t):return {p.name:p for p in m.parts(clip=c,time=float(t))}
def stats(a):return {'RMS':float(np.sqrt(np.mean(a*a))),'p95':float(np.quantile(a,.95)),'max':float(a.max())}
def native_delta(a,b):return max(float(np.linalg.norm(a[k].points-b[k].points,axis=1).max()*1000)for k in a)
tic=time.monotonic();outrows=[];private=[];stock={a:[]for a in 'AB'};roster=[];dist={a:[]for a in 'AB'};dense_store={}
for i,p in enumerate(starts):
 row={'start_index':i,'source_walk_start_phase':float(p),'arms':{}}
 common_walk=np.asarray([sole(src,'Walk_Loop',source_times('A',i,float(t))[0])for t in dense]) # actual shared source before source Run choice, source rate unchanged
 # Equal physical midpoint; same original Walk source context proof shared across A/B.
 mid=times[1];tw,_=source_times('A',i,mid);old,mold=proper(allparts(src,'Walk_Loop',tw))
 for a in 'AB':
  ss=np.asarray([sole(g[a],clipname(i),t)for t in dense]);rr=np.asarray([sole(src,'Run_Loop',source_times(a,i,float(t))[1])for t in dense])
  # Dense native true source material observations; never material-ground truth.
  minc=ss[...,1].min(2);minw=common_walk[...,1].min(2);minr=rr[...,1].min(2)
  yc=np.quantile(ss[...,1],.05,axis=2);yw=np.quantile(common_walk[...,1],.05,axis=2);yr=np.quantile(rr[...,1],.05,axis=2)
  expected_any=(yw<=thr).any(1)&(yr<=thr).any(1);actual_any=(yc<=thr).any(1);joint_low=(yw<=thr)&(yr<=thr)
  gross=np.maximum(yc-np.maximum(yw,yr),0);under=np.maximum(np.minimum(minw,minr)-minc,0);pen=np.maximum(floor-minc,0)
  persistent=(ss[1:-1,...,1]<=thr)&(ss[:-2,...,1]<=thr)&(ss[2:,...,1]<=thr)
  vel=(ss[2:]-ss[:-2])/(2*h);vref=np.array([(1-smooth(t))*vw+smooth(t)*vr for t in dense[1:-1]])
  error=np.linalg.norm(vel[...,[0,2]]-vref[:,None,None,:],axis=-1)[persistent];dist[a].append(error)
  expected=int(expected_any.sum());actual_retained=int((expected_any&actual_any).sum())
  # One-sided exact source pose material velocity vs sampled native transition
  # interpolation at both actual continuation boundaries.
  w0,r0=source_times(a,i,0);w1,r1=source_times(a,i,DURATION);g0=sole(g[a],clipname(i),0);g1=sole(g[a],clipname(i),DURATION)
  v0=(sole(g[a],clipname(i),fd)-g0)/fd;v1=(g1-sole(g[a],clipname(i),DURATION-fd))/fd
  s0=(sole(src,'Walk_Loop',w0)-sole(src,'Walk_Loop',(w0-fd)%WALK))/fd;s1=(sole(src,'Run_Loop',(r1+fd)%RUN)-sole(src,'Run_Loop',r1))/fd
  jumps=[stats(np.linalg.norm(v0-s0,axis=2).ravel()),stats(np.linalg.norm(s1-v1,axis=2).ravel())]
  a0=allparts(g[a],clipname(i),0);a1=allparts(g[a],clipname(i),DURATION);e0=allparts(src,'Walk_Loop',w0);e1=allparts(src,'Run_Loop',r1)
  endpoints=[native_delta(a0,e0),native_delta(a1,e1)]
  # Actual fixed midpoint physical scope, exact same source triangle row IDs.
  _,tr=source_times(a,i,mid);nxt,mnxt=proper(allparts(src,'Run_Loop',tr));cur,mcur=proper(allparts(g[a],clipname(i),mid));ctx={}
  for k in sorted(set(old)|set(nxt)|set(cur)):
   ws=set(map(tuple,old.get(k,[])));rs=set(map(tuple,nxt.get(k,[])));cs=set(map(tuple,cur.get(k,[])));u=ws|rs
   ctx[k]={'source_Walk':len(ws),'source_Run':len(rs),'source_union':len(u),'candidate':len(cs),'novel_exact_ids_vs_source_union':len(cs-u),'count_nonincrease_vs_union':len(cs)<=len(u)}
  private.append({'start_index':i,'arm':a,'source_walk':{k:v.tolist()for k,v in old.items()},'source_run':{k:v.tolist()for k,v in nxt.items()},'candidate':{k:v.tolist()for k,v in cur.items()}})
  row['arms'][a]={'source_Run_start_phase':run_phase(a,p),'actual_dense_native_material_sample_count':len(dense),'actual_held_expected_any_low_support_frame_count':expected,'actual_expected_retained_any_low_count':actual_retained,'actual_sole_low_support_pose_count':int(actual_any.sum()),'actual_jointly_low_same_foot_pose_occurrences':int(joint_low.sum()),'gross_joint_low_lift_gt5mm':int((joint_low&(gross>5)).sum()),'actual_max_gross_lift_jointly_low_mm':float(gross[joint_low].max())if joint_low.any()else None,'max_below_actual_source_min_envelope_mm':float(under.max()),'max_below_virtual_floor_proxy_mm':float(pen.max()),'actual_candidate_persistent_low_material_vertex_count':int(len(error)),'actual_conveyor_XZ_residual_mm_s':stats(error)if len(error)else None,'actual_start_end_sole_boundary_velocity_jump_mm_s':jumps,'actual_full_endpoint_source_world_delta_mm':endpoints,'actual_mid_source_times_s':[tw,tr],'actual_source_Walk_mid_context':mold,'actual_source_Run_mid_context':mnxt,'actual_candidate_mid_context':mcur,'actual_mid_exact_source_union_proper_pairs':ctx}
  dense_store[f'{i}_{a}_p05']=yc;dense_store[f'{i}_{a}_source_Walk_p05']=yw;dense_store[f'{i}_{a}_source_Run_p05']=yr
  print(i,a,'phase',run_phase(a,p),'support',actual_retained,expected,'vel',len(error),None if not len(error)else stats(error)['RMS'],'under',float(under.max()),'novel',sum(v['novel_exact_ids_vs_source_union']for v in ctx.values()),'elapsed',time.monotonic()-tic,flush=True)
  for t in times:stock[a].append(leg(g[a],clipname(i),t).astype('<f4'))
 for t in times:roster.append({'start_index':i,'clip':clipname(i),'time':float(t),'label':f'{i}_{t:.6f}'})
 outrows.append(row);(D/'partial-held-rows.json').write_text(json.dumps(outrows,indent=2)+'\n')
 if time.monotonic()-tic>225:raise RuntimeError('actual held wall time exceeded')
# Native full original source clip and other native document untouched.
reg=[]
for c,t in [('Walk_Loop',.173),('Run_Loop',.332),('Idle_Loop',.41)]:
 p=allparts(src,c,t)
 reg.append({'source_clip':c,'source_time':t,'actual_original_world_delta_mm':{a:native_delta(p,allparts(g[a],c,t))for a in 'AB'}})
arms={}
for a in 'AB':
 rs=[r['arms'][a]for r in outrows];N=sum(x['actual_held_expected_any_low_support_frame_count']for x in rs);ret=sum(x['actual_expected_retained_any_low_count']for x in rs);rate=ret/N if N else None
 vv=np.concatenate(dist[a]);m=stats(vv)if len(vv)else None;below=max(x['max_below_actual_source_min_envelope_mm']for x in rs);pen=max(x['max_below_virtual_floor_proxy_mm']for x in rs);bd=max(v['RMS']for x in rs for v in x['actual_start_end_sole_boundary_velocity_jump_mm_s']);counts=Counter()
 for x in rs:
  for v in x['actual_mid_exact_source_union_proper_pairs'].values():
   for k in ['source_Walk','source_Run','source_union','candidate','novel_exact_ids_vs_source_union']:counts[k]+=v[k]
 arms[a]={'pooled_actual_persistent_low_material_vertex_count':len(vv),'pooled_actual_conveyor_XZ_residual_mm_s':m,'expected_any_support_count':N,'retained_expected_any_support_count':ret,'retained_expected_any_support_rate':rate,'max_virtual_proxy_penetration_mm':pen,'max_below_actual_source_input_min_envelope_mm':below,'max_actual_boundary_velocity_jump_RMS_mm_s':bd,'total_actual_mid_exact_pairs':dict(counts),'gates_pre_live':{'G1_original_native_custody_and_full_endpoint_source_world':max(x['actual_original_world_delta_mm'][a]for x in reg)<=1e-7 and all(max(x['actual_full_endpoint_source_world_delta_mm'])<=.05 for x in rs),'G2_actual_source_envelope_and_support_proxy':N>=10 and rate>=.90 and below<=2 and pen<=3 and all(x['gross_joint_low_lift_gt5mm']==0 for x in rs),'G3_actual_virtual_conveyor_residual':len(vv)>=100 and m['RMS']<=400,'G4_source_boundary_velocity_RMS':bd<=500,'G5_exact_actual_lowerleg_source_union_physical':all(v['novel_exact_ids_vs_source_union']==0 and v['count_nonincrease_vs_union']for x in rs for v in x['actual_mid_exact_source_union_proper_pairs'].values())}}
A,B=arms['A'],arms['B'];a=A['pooled_actual_conveyor_XZ_residual_mm_s'];b=B['pooled_actual_conveyor_XZ_residual_mm_s'];comparable=[r for r in outrows if min(r['arms']['A']['actual_candidate_persistent_low_material_vertex_count'],r['arms']['B']['actual_candidate_persistent_low_material_vertex_count'])>=100]
cmp={'C1_pooled_conveyor_gain_ge10pct_and100mm_s':a is not None and b is not None and min(A['pooled_actual_persistent_low_material_vertex_count'],B['pooled_actual_persistent_low_material_vertex_count'])>=100 and b['RMS']<=.9*a['RMS']and a['RMS']-b['RMS']>=100,'C2_per_start_contact_residual_noninferior':len(comparable)>=2 and all(r['arms']['B']['actual_conveyor_XZ_residual_mm_s']['RMS']<=r['arms']['A']['actual_conveyor_XZ_residual_mm_s']['RMS']+100 for r in comparable) and all(r['arms']['B']['actual_candidate_persistent_low_material_vertex_count']>=100 for r in outrows if r['arms']['A']['actual_candidate_persistent_low_material_vertex_count']>=100),'C3_support_penetration_boundary_noninferior':A['retained_expected_any_support_rate']is not None and B['retained_expected_any_support_rate']is not None and B['retained_expected_any_support_rate']>=A['retained_expected_any_support_rate']-.05 and B['max_virtual_proxy_penetration_mm']<=A['max_virtual_proxy_penetration_mm']+1 and B['max_below_actual_source_input_min_envelope_mm']<=A['max_below_actual_source_input_min_envelope_mm']+1 and B['max_actual_boundary_velocity_jump_RMS_mm_s']<=A['max_actual_boundary_velocity_jump_RMS_mm_s']+100,'C4_source_union_novel_pair_occurrences_nonincrease':B['total_actual_mid_exact_pairs']['novel_exact_ids_vs_source_union']<=A['total_actual_mid_exact_pairs']['novel_exact_ids_vs_source_union']}
out={'scope':'Actual native source-derived transition, actual corrected real sole material support floor/virtual conveyor proxies only; no actual author transition/ground truth. Source-relative exact physics uses union of each arm actual source input poses at same midpoint, not ideal blend truth. Lower leg selected original native triangles/all34 context; not global body safety.','arms':arms,'B_comparative':cmp,'comparable_start_indices': [r['start_index']for r in comparable],'rows':outrows,'native_original_clip_regressions':reg,'elapsed_s':time.monotonic()-tic}
(D/'evaluation.json').write_text(json.dumps(out,indent=2)+'\n');(D/'private-held-pair-ids.json').write_text(json.dumps(private,separators=(',',':'))+'\n');(D/'stock-roster.json').write_text(json.dumps(roster,indent=2)+'\n');np.savez_compressed(D/'private-stock-expected.npz',**{a:np.asarray(v)for a,v in stock.items()});np.savez_compressed(D/'private-dense-sole-p05.npz',times=dense,**dense_store)
print(out['arms'],out['B_comparative'],'elapsed',out['elapsed_s'])
