"""Actual true author native pivot and independent held real source poses read only after scalar estimates frozen."""
from qualify import *
from estimate import solve,rigid as pose_rigid
def stat(x):
 x=np.asarray(x);return {'RMS':float(np.sqrt(np.mean(x*x))),'max':float(x.max())}
def main():
 t=time.monotonic();g=PosedGLB(SRC);assert SHA(SRC)=='debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede';id0=next(i for i,n in enumerate(g.nodes)if n.get('name')=='thigh_l');truth=g.world()[id0][:3,3];r=json.loads((D/'private-estimated-pivots.json').read_text())['arms'];P={a:np.asarray(x['conditional_or_unique_pivot_xyz_m'])for a,x in r.items()};prior=np.asarray(np.load(D/'private-source-material-roster.npz')['prior']);q=np.load(D/'private-source-material-roster.npz')
 dev=json.loads((D/'private-training-exact-precision-diagnostic.json').read_text());precision={a:solve(dev['arms'][a],prior)for a in 'AB'};Aaxis=np.asarray(r['A']['null_axis']);line_dist=float(np.linalg.norm((truth-P['A'])-Aaxis*((truth-P['A'])@Aaxis))*1000)
 rest={a:{'actual_rest_true_pivot_error_mm':float(np.linalg.norm(p-truth)*1000),'actual_same_material_full_precision_vs_rounded_mm':float(np.linalg.norm(np.asarray(precision[a]['conditional_or_unique_pivot_xyz_m'])-p)*1000)}for a,p in P.items()}
 rows=[];visual_held=[];stock=[];roster=[];markers=np.concatenate([q[k+'_raw9']for k in GROUPS]);world=np.vstack([q[k+'_rest9']for k in GROUPS])
 # All original stock source training/held poses measured at same material IDs, no new geometry.
 for c,f in TRAIN+HELD:
    tm=float(f*g.clip_length(c));part=g.parts(only=[OWNER],clip=c,time=tm)[0];stock.append(part.points[markers].astype('<f4'));roster.append({'clip':c,'phase':f,'time':tm})
 for c,f in HELD:
    tm=float(f*g.clip_length(c));pose=g.parts(only=[OWNER],clip=c,time=tm)[0].points;true=g.world(moved=g._at_time(c,tm))[id0][:3,3];trans=[]
    for name in GROUPS:
       p=q[name+'_rest9'];z=quant(pose[q[name+'_raw9']]);R,v,err=pose_rigid(p,z);trans.append((R,v,float(np.max(err)*1e3)))
    visual={'clip':c,'phase':f,'time':tm,'true':true.tolist()};rec={'clip':c,'phase':f,'time':tm,'actual_source_held_rigid_max_mm':max(x[2]for x in trans),'arms':{}}
    for a,x in P.items():
       u,v=[R@x+z for R,z,_ in trans];mid=(u+v)/2;visual[a]=mid.tolist();rec['arms'][a]={'actual_held_two_group_probes_gap_mm':float(np.linalg.norm(u-v)*1000),'actual_source_world_joint_probe_center_error_mm':float(np.linalg.norm(mid-true)*1000)}
    rows.append(rec);visual_held.append(visual)
 agg={a:{'world_center_error_mm':stat([x['arms'][a]['actual_source_world_joint_probe_center_error_mm']for x in rows]),'two_group_held_gap_mm':stat([x['arms'][a]['actual_held_two_group_probes_gap_mm']for x in rows])}for a in 'AB'}
 ea,eb=[rest[a]['actual_rest_true_pivot_error_mm']for a in 'AB'];gates={
 'G1_equal_actual_native_material_observation_and_custody':all(x['total_actual_posed_material_observations']==18 and x['native_rigid_fit_max_mm']<=.15 for x in r.values()) and all(x['actual_source_held_rigid_max_mm']<=.15 for x in rows),
 'G2_A_ambiguity_B_unique_qualified':r['A']['rank']==2 and not r['A']['unique_pivot_qualified']and r['B']['rank']==3 and r['B']['unique_pivot_qualified'] and r['B']['singular_values'][-1]>=.1 and r['B']['condition_of_qualified_subspace']<=20,
 'G3_true_source_line_and_unique_rest_center_accuracy':line_dist<=2 and eb<=1.5,
 'G4_true_source_B_point_gain_vs_A_conditional_prior_representative':eb<=.5*ea and ea-eb>=3,
 'G5_actual_new_held_world_probe_center_and_gap':agg['B']['world_center_error_mm']['RMS']<=2 and agg['B']['world_center_error_mm']['max']<=3 and agg['B']['two_group_held_gap_mm']['max']<=1,
 'G6_true_same_material_measurement_precision_stability':rest['B']['actual_same_material_full_precision_vs_rounded_mm']<=1,
 }
 out={'scope':'original actual native source pivot evaluator only, two actual measured source material rigid transforms per probe; no mesh/rig edit/no automatic detector or image-only claim','rest':rest,'actual_A_line_true_source_pivot_distance_mm':line_dist,'actual_shared_prior_true_pivot_error_mm':float(np.linalg.norm(prior-truth)*1000),'actual_estimated_conditioning':{a:{k:x for k,x in r[a].items()if k!='conditional_or_unique_pivot_xyz_m'}for a in 'AB'},'held':rows,'held_aggregate':agg,'gates_pre_live':gates,'elapsed_s':time.monotonic()-t}
 (D/'evaluation.json').write_text(json.dumps(out,indent=2)+'\n');(D/'private-truth-visual.json').write_text(json.dumps({'true_rest':truth.tolist(),'A':P['A'].tolist(),'B':P['B'].tolist(),'prior':prior.tolist(),'Aaxis':Aaxis.tolist(),'held':visual_held},indent=2)+'\n');(D/'stock-roster.json').write_text(json.dumps(roster,indent=2)+'\n');np.savez_compressed(D/'private-stock-expect.npz',markers=markers,world=stock)
 print(json.dumps(out,indent=2))
if __name__=='__main__':main()
