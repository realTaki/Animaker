"""Actual held/native evaluation; all source/candidate geometry stays native. No candidate selection."""
from pathlib import Path
import sys,json,time
import numpy as np
from scipy.spatial.transform import Rotation as R
D=Path(__file__).resolve().parent;C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB
from importlib import import_module
gate=import_module('equivalent-batched-crossing')
g={'A':PosedGLB(C/'dist/pilot/anime-pilot-quad.glb'),'B':PosedGLB(D/'private-B.glb')};source=np.load(D/'private-source-leg-domain.npz');I=source['I'];first=source['first'];ix=source['ix'];selected=source['selected'];affected=source['affected'];ts=source['original_times'];T=float(ts[-1]);E=float(ts[1]);L=T-float(ts[-2]);clip='Run_Loop';h=1e-5
br=json.loads((D/'build-receipt.json').read_text());add=br['actual_added_native_times_s'];targets=['thigh_r','calf_r','foot_r','ball_r']
# Source-defined exact float32 time grid and fixed fractions, not candidate-selected.
expect=list(map(float,np.r_[(E*np.array([.125,.375,.625,.875])).astype('<f4'),(T-L*np.array([.875,.625,.375,.125])).astype('<f4')]));assert add==expect
knots=[('seam',0.)]+[(f'out_added_{i}',x)for i,x in enumerate(add[:4])]+[('out_original_neighbor',E),('in_original_neighbor',float(ts[-2]))]+[(f'in_added_{i}',x)for i,x in enumerate(add[4:])]
held=[{'label':f'{side}_{u}','t':float(u*E if side=='out'else T-u*L),'side':side,'fraction':u}for side in ['out','in']for u in [.0625,.25,.5,.75,.9375]]
assert all(all(abs(z['t']-x)>1e-6 for x in add)for z in held)
def parts(arm,t,c=clip):return {p.name:p for p in g[arm].parts(clip=c,time=float(t))}
def leg(arm,t):return g[arm].parts(only=['Legs/0'],clip=clip,time=float(t))[0].points
def sample(arm,t):return leg(arm,t%T)
def stats(x):
 return {'RMS':float(np.sqrt(np.mean(x*x))),'p95':float(np.quantile(x,.95)),'max':float(x.max())}
def normals(P):
 v=P[first][I[selected]];n=np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]);a=np.linalg.norm(n,axis=1);return n,a
def physical(parts0):
 leg0=parts0['Legs/0'];Q=leg0.points[first];dup=float(np.max(np.linalg.norm(leg0.points-Q[ix],axis=1))*1000);assert dup<1e-6
 v=Q[I[selected]].reshape(-1,3);lo=v.min(0);hi=v.max(0);ret={'Legs_self_or_complement':gate.exact_batch(Q,I,selected)};skip=[]
 for n,x in parts0.items():
  if n=='Legs/0':continue
  if (x.points.max(0)<lo).any()or(x.points.min(0)>hi).any():skip.append(n);continue
  q=x.points[x.triangles];keep=((q.min(1)<=hi)&(q.max(1)>=lo)).all(1)
  if keep.any():ret[n]=gate.cross_batch(Q,I,x.points,x.triangles,selected_a=selected,selected_b=keep)
  else:skip.append(n)
 return ret,dup,skip
tic=time.monotonic()
# All true original keys and every native local channel value; source keys/values
# identical by binary build audit, independently evaluate local tuple maps.
local_max=0.
for t in ts:
 a,b=(g[x]._at_time(clip,float(t))for x in 'AB');assert a.keys()==b.keys()
 local_max=max(local_max,max(float(np.max(abs(a[k]-b[k])))for k in a))
reg=[]
for label,c,t in [('bind',None,0.),('start',clip,0),('first_key',clip,E),('mid_original',clip,float(ts[len(ts)//2])),('mid_interior',clip,float((ts[28]+ts[29])/2)),('penultimate',clip,float(ts[-2])),('end',clip,T),('unrelated_idle','Idle_Loop',.41)]:
 a,b=(parts(x,t,c)for x in 'AB');assert a.keys()==b.keys()
 mm=max(float(np.max(np.linalg.norm(a[k].points-b[k].points,axis=1))*1000)for k in a);reg.append({'label':label,'time':t,'actual_native_world_max_difference_mm':mm})
# Actual sampled one-sided vertex velocity jumps over entire near-seam knot roster.
krows=[];allj={a:[]for a in 'AB'};allsp={a:[]for a in 'AB'};array_rows={}
for label,t in knots:
 row={'label':label,'t':t,'arms':{}}
 for a in 'AB':
  p=sample(a,t);p0=sample(a,t-h);p1=sample(a,t+h);v0=(p-p0)[affected]*1000/h;v1=(p1-p)[affected]*1000/h;j=np.linalg.norm(v1-v0,axis=1);s=np.maximum(np.linalg.norm(v0,axis=1),np.linalg.norm(v1,axis=1));allj[a].append(j);allsp[a].append(s);row['arms'][a]={'velocity_jump_mm_s':stats(j),'one_sided_max_speed_mm_s':stats(s)}
  array_rows[f'{label}_{a}']=j
 krows.append(row)
print('seam',krows[0],flush=True)
metrics={}
for a in 'AB':
 ja=np.asarray(allj[a]);sp=np.asarray(allsp[a]);metrics[a]={'seam_affected_raw_velocity_jump_mm_s':stats(ja[0]),'maximum_per_vertex_jump_over_all_seam_neighbor_added_knots_mm_s':stats(ja.max(0)),'pooled_knot_squared_jump_RMS2_sum':float(np.mean(ja*ja,axis=1).sum()),'all_knot_one_sided_speed_mm_s':stats(sp.max(0))}
# Source deviation at fixed interior held times and every added knot; actual all 34 native parts.
deviation=[];contactrows=[];private_ids=[];stock=[];stockP={a:[]for a in 'AB'}
for rr in held+[{'label':label,'t':t}for label,t in knots if 'added'in label]:
 t=rr['t'];p={a:parts(a,t)for a in 'AB'};a=p['A']['Legs/0'].points;b=p['B']['Legs/0'].points
 d=np.linalg.norm(a-b,axis=1)*1000;outside=float(max([d[~affected].max()]+[np.linalg.norm(p['A'][n].points-p['B'][n].points,axis=1).max()*1000 for n in p['A']if n!='Legs/0']))
 va,aa=normals(a);vb,bb=normals(b);mask=aa>1e-12;good=bb>1e-12
 ratios=bb[mask]/aa[mask];dot=np.sum(va[mask]*vb[mask],axis=1)
 local_a=g['A']._at_time(clip,t);local_b=g['B']._at_time(clip,t)
 angular=[]
 for k in local_a:
  if g['A'].nodes[k[0]].get('name')in targets and k[1]=='rotation':angular.append(float((R.from_quat(local_a[k])*R.from_quat(local_b[k]).inv()).magnitude()*180/np.pi))
 row={**rr,'actual_affected_delta_mm':stats(d[affected]),'unaffected_all_context_max_mm':outside,'target_angle_delta_deg':max(angular),'source_low_double_area':int((~mask).sum()),'new_low_double_area':int((mask&~good).sum()),'min_double_area_ratio_nondegenerate_source':float(ratios.min()),'orientation_nonpositive_count':int((dot<=0).sum())};deviation.append(row)
 if 'fraction'in rr:
  r0,dupa,skipa=physical(p['A']);r1,dupb,skipb=physical(p['B']);out={}
  for key in sorted(set(r0)|set(r1)):
   av=set(map(tuple,r0.get(key,[])));bv=set(map(tuple,r1.get(key,[])));out[key]={'A':len(av),'B':len(bv),'novel_exact_ids':len(bv-av),'lost':len(av-bv),'count_nonincrease':len(bv)<=len(av)}
  contactrows.append({'label':rr['label'],'t':t,'actual_all_34_owner_context':True,'A_bbox_disjoint':skipa,'B_bbox_disjoint':skipb,'A_weld_world_max_mm':dupa,'B_weld_world_max_mm':dupb,'owners':out})
  private_ids.append({'label':rr['label'],'A':{k:v.tolist()for k,v in r0.items()},'B':{k:v.tolist()for k,v in r1.items()}})
  stock.append({'label':rr['label'],'time':t,'wrapped_time':t+(T if rr['side']=='out'else 0.)})
  for q in 'AB':stockP[q].append(p[q]['Legs/0'].points.astype('<f4'))
  print(rr['label'],'delta_max',row['actual_affected_delta_mm']['max'],'contacts',out,flush=True)
  # Actual wall caps preserved, save any completed rows on controlled stop.
  if time.monotonic()-tic>240:raise RuntimeError('actual held CPU time cap exceeded')
# Exact loop wrap seam and original key controls for native standard reader.
for label,t,wrap in [('seam',0.,T),('first_key',E,T+E),('last_before',float(ts[-2]),float(ts[-2]))]:
 stock.append({'label':label,'time':t,'wrapped_time':wrap})
 for q in 'AB':stockP[q].append(leg(q,t).astype('<f4'))
np.savez_compressed(D/'private-stock-expected.npz',**{a:np.asarray(v)for a,v in stockP.items()});(D/'stock-roster.json').write_text(json.dumps(stock,indent=2)+'\n')
np.savez_compressed(D/'private-velocity-arrays.npz',**array_rows);(D/'private-actual-contact-ids.json').write_text(json.dumps(private_ids,separators=(',',':'))+'\n')
A,B=metrics['A'],metrics['B'];ma=A['maximum_per_vertex_jump_over_all_seam_neighbor_added_knots_mm_s'];mb=B['maximum_per_vertex_jump_over_all_seam_neighbor_added_knots_mm_s']
gates={'G1_original_native_key_and_unrelated_context':local_max<=1e-12 and max(r['actual_native_world_max_difference_mm']for r in reg)<=1e-7 and all(z['unaffected_all_context_max_mm']<=1e-7 for z in deviation),'G2_true_affected_seam_RMS_reduction70pct':B['seam_affected_raw_velocity_jump_mm_s']['RMS']<=.3*A['seam_affected_raw_velocity_jump_mm_s']['RMS'],'G3_full_knot_velocity_jump_and_speed_nonregression':mb['p95']<=1.05*ma['p95'] and mb['max']<=1.05*ma['max'] and B['pooled_knot_squared_jump_RMS2_sum']<=1.05*A['pooled_knot_squared_jump_RMS2_sum'] and B['all_knot_one_sided_speed_mm_s']['max']<=1.12*A['all_knot_one_sided_speed_mm_s']['max'],'G4_actual_near_seam_design_deviation_and_facet_guard':all(z['actual_affected_delta_mm']['max']<=5 and z['target_angle_delta_deg']<=1 and z['new_low_double_area']==0 and z['min_double_area_ratio_nondegenerate_source']>=.25 and z['orientation_nonpositive_count']==0 for z in deviation),'G5_actual_all_owner_source_relative_held_contact':all(v['novel_exact_ids']==0 and v['count_nonincrease']for z in contactrows for v in z['owners'].values())}
r={'scope':'Actual native Pilot Run_Loop original A vs B four right-leg channel new near-seam samples, exact original source keys, not perfect-motion ground truth. Real source-derived diagnostics only.','gates_pre_live':gates,'source_and_candidate_original_key_local_max':local_max,'native_world_regression':reg,'knot_rows':krows,'velocity_metrics':metrics,'actual_deviation_rows':deviation,'actual_all_owner_contact_rows':contactrows,'elapsed_s':time.monotonic()-tic}
(D/'evaluation.json').write_text(json.dumps(r,indent=2)+'\n');print(gates,metrics,'elapsed',r['elapsed_s'])
