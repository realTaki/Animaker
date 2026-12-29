"""Held actual author-right controlled target vs A/B native predictions; no candidate fitting."""
from pathlib import Path
import sys,json,time
import numpy as np
from scipy.spatial.transform import Rotation as R
D=Path(__file__).resolve().parent;C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB
from physical import dom,proper
source=PosedGLB(C/'dist/pilot/anime-pilot-quad.glb');g={'T':PosedGLB(D/'private-T-controlled.glb'),'A':PosedGLB(D/'private-A.glb'),'B':PosedGLB(D/'private-B.glb')}
br=json.loads((D/'build-receipt.json').read_text());q=json.loads((D/'source-qualification.json').read_text());nodes=q['selected_8_nodes'];names=[source.nodes[k]['name']for k in nodes];clip='e60_controlled_reflect';times=np.load(D/'private-input-neutral-left.npz')['times'].astype(float)
held=[{'label':f'mid_{i}_{i+1}','time':float((times[i]+times[i+1])/2),'original_key_left':i}for i in [7,27,47,67,87,107]]
def parts(m,t,cl=clip):return {p.name:p for p in m.parts(clip=cl,time=t)}
def stats(a):return {'RMS':float(np.sqrt(np.mean(a*a))),'p95':float(np.quantile(a,.95)),'max':float(a.max())}
def raw_delta(P,Q):return np.linalg.norm(P-Q,axis=1)*1000
def angles(a,b):
 x=np.asarray([a[k,'rotation']for k in nodes]);y=np.asarray([b[k,'rotation']for k in nodes]);return (R.from_quat(x)*R.from_quat(y).inv()).magnitude()*180/np.pi
def normals(p,k):
 d=dom[k];t=p.points[d['first']][d['I'][d['selected']]];n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);return n,np.linalg.norm(n,axis=1)
rows=[];ids=[];stock={a:{k:[]for k in dom}for a in ['T','A','B','R']};tic=time.monotonic();reg=[]
# Native document source original clips unchanged; selected controlled target actual Right values, all other target/candidates actual exact neutral local channels.
for t in [0.,4.,2.,float((times[50]+times[51])/2)]:
 old=parts(source,t,'Helm_Loop');a={k:parts(v,t,'Helm_Loop')for k,v in g.items()}
 reg.append({'native_original_neutral_time':t,'max_world_delta_mm':{k:max(raw_delta(x.points,old[n].points).max()for n,x in aa.items())for k,aa in a.items()}})
# Verify exact selected target versus author Right local values (evaluator). No A/B optimization uses these.
for t0 in held:
 t=t0['time'];local={a:m._at_time(clip,t)for a,m in g.items()};truth=source._at_time('Helm_Right',t);n=source._at_time('Helm_Loop',t)
 assert max(float(x)for x in angles(local['T'],truth))<1e-10
 row={**t0,'arms':{},'controlled_target_author_local_angle_max':float(angles(local['T'],truth).max())}
 allpose={a:parts(m,t)for a,m in g.items()};nn=parts(source,t,'Helm_Loop');rr=parts(source,t,'Helm_Right')
 assert len(allpose['T'])==34 and all(pp.keys()==allpose['T'].keys()for pp in [allpose['A'],allpose['B'],nn,rr])
 target=allpose['T'];row['original_author_full_Right_vs_controlled_target_reporting_only']={'all_raw_world_mm':stats(np.concatenate([raw_delta(rr[k].points,target[k].points)for k in target])),'affected_world_mm':stats(np.concatenate([raw_delta(rr[k].points,target[k].points)[dom[k]['affected']]for k in dom]))}
 armposes={a:g[a].world(moved=v)for a,v in local.items()}
 cT,mT=proper(target);row['controlled_target_actual_proper_count']=mT
 for a in 'AB':
  p=allpose[a];val=[];outer=[];owners={}
  for k,x in p.items():
   d=raw_delta(x.points,target[k].points)
   if k in dom:
    keep=dom[k]['affected'];val.append(d[keep]);outer.append(d[~keep].max());u,ar=normals(target[k],k);v,br0=normals(x,k);m=ar>1e-12;good=br0>1e-12;dot=np.sum(u[m]*v[m],axis=1);owners[k]={'affected_world_delta_mm':stats(d[keep]),'source_low_area':int((~m).sum()),'new_low_area':int((m&~good).sum()),'min_area_ratio':float((br0[m]/ar[m]).min()),'nonpositive_orientation':int((dot<=0).sum())}
   else:outer.append(d.max())
  err=angles(local[a],local['T']);nonarm=max(float(np.max(abs(v-n[k])))for k,v in local[a].items()if k[0]not in nodes or k[1]!='rotation')
  c,x=proper(p);ctx={}
  for k in sorted(set(c)|set(cT)):
   tset=set(map(tuple,cT.get(k,[])));aset=set(map(tuple,c.get(k,[])));ctx[k]={'T':len(tset),'candidate':len(aset),'novel_exact_ids':len(aset-tset),'lost':len(tset-aset),'count_nonincrease':len(aset)<=len(tset)}
  jointd=np.array([np.linalg.norm(armposes[a][k][:3,3]-armposes['T'][k][:3,3])*1000 for k in nodes])
  row['arms'][a]={'angular_error_deg':stats(err),'per_channel_angle_error_deg':{n:float(v)for n,v in zip(names,err)},'affected_raw_world_error_mm':stats(np.concatenate(val)),'unchanged_nonarm_local_max':nonarm,'unchanged_world_nonaffected_max_mm':float(max(outer)),'actual_selected_joint_pivot_world_mm':stats(jointd),'owners_shape':owners,'actual_full_context':x,'source_relative_proper_contact':ctx}
  ids.append({'label':t0['label'],'arm':a,'target':{k:v.tolist()for k,v in cT.items()},'candidate':{k:v.tolist()for k,v in c.items()}})
 for a,p in [*allpose.items(),('R',rr)]:
  for k in dom:stock[a][k].append(np.ascontiguousarray(p[k].points,'<f4'))
 rows.append(row);print(t0['label'],[(a,row['arms'][a]['angular_error_deg']['RMS'],row['arms'][a]['affected_raw_world_error_mm']['RMS'],sum(v['novel_exact_ids']for v in row['arms'][a]['source_relative_proper_contact'].values()))for a in 'AB'],'elapsed',time.monotonic()-tic,flush=True)
 # Preserve partial actual receipt if wall cap is reached.
 (D/'partial-held-rows.json').write_text(json.dumps(rows,indent=2)+'\n')
 if time.monotonic()-tic>225:raise RuntimeError('actual held contact wall cap exceeded')
absout={}
for a in 'AB':
 rr=[x['arms'][a]for x in rows];absout[a]={'mean_held_angle_RMS_deg':float(np.mean([x['angular_error_deg']['RMS']for x in rr])),'mean_held_world_RMS_mm':float(np.mean([x['affected_raw_world_error_mm']['RMS']for x in rr])),'gates_pre_live':{'G1_original_custody_and_neutral_other_context':max(x['max_world_delta_mm'][a]for x in reg)<=1e-7 and all(x['unchanged_nonarm_local_max']<=1e-12 and x['unchanged_world_nonaffected_max_mm']<=1e-7 for x in rr),'G2_actual_target_local_and_world_adequacy':all(x['angular_error_deg']['RMS']<=3 and x['angular_error_deg']['max']<=12 and x['affected_raw_world_error_mm']['RMS']<=10 and x['affected_raw_world_error_mm']['max']<=35 for x in rr),'G3_same_source_actual_facet_nonregression':all(v['new_low_area']==0 and v['min_area_ratio']>=.25 and v['nonpositive_orientation']==0 for x in rr for v in x['owners_shape'].values()),'G4_actual_source_controlled_target_strict_contact':all(v['novel_exact_ids']==0 and v['count_nonincrease']for x in rr for v in x['source_relative_proper_contact'].values())}}
A,B=absout['A'],absout['B'];cmp={'C1_held_mean_world_gain_ge_10pct_and_.25mm':B['mean_held_world_RMS_mm']<=.9*A['mean_held_world_RMS_mm']and A['mean_held_world_RMS_mm']-B['mean_held_world_RMS_mm']>=.25,'C2_held_mean_angle_gain_ge_10pct_and_.05deg':B['mean_held_angle_RMS_deg']<=.9*A['mean_held_angle_RMS_deg']and A['mean_held_angle_RMS_deg']-B['mean_held_angle_RMS_deg']>=.05,'C3_each_held_world_and_angle_noninferior':all(x['arms']['B']['affected_raw_world_error_mm']['RMS']<=x['arms']['A']['affected_raw_world_error_mm']['RMS']+.25 and x['arms']['B']['angular_error_deg']['RMS']<=x['arms']['A']['angular_error_deg']['RMS']+.05 for x in rows)}
out={'scope':'Actual authored Right selected 8 local channels with identical shared native neutral nonarm context T, never used in A/B. Full original actual Right is descriptor only. Held six source native subframes; real known source authored rig, not capture or ideal mirror truth.','arms':absout,'B_comparative':cmp,'rows':rows,'original_other_clip_native_regression':reg,'elapsed_s':time.monotonic()-tic}
(D/'evaluation.json').write_text(json.dumps(out,indent=2)+'\n');(D/'private-held-pair-ids.json').write_text(json.dumps(ids,separators=(',',':'))+'\n');(D/'stock-roster.json').write_text(json.dumps(held,indent=2)+'\n')
np.savez_compressed(D/'private-stock-expected.npz',**{a+'_'+k.split('/')[0]:np.asarray(v)for a,dd in stock.items()for k,v in dd.items()})
print(out['arms'],out['B_comparative'],'elapsed',out['elapsed_s'])
