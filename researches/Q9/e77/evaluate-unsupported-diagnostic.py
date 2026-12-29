"""Independent actual source weight/owner truth read and held material+actual pose evaluation after candidate transforms freeze."""
from qualify import *
from discover import label,model,THR,MARGIN
def summary(pred,labs,strong):
 pure=labs>=0;correct=pure&(pred==labs);wrong=pure&(pred>=0)&(pred!=labs)
 return {'actual_pure_count':int(pure.sum()),'actual_pure_correct':int(correct.sum()),'actual_pure_wrong':int(wrong.sum()),'actual_pure_abstain':int((pure&(pred<0)).sum()),'pure_correct_rate':float(correct.sum()/pure.sum()),'actual_strong_mixed_count':int(strong.sum()),'strong_mixed_abstain_count':int((strong&(pred<0)).sum()),'strong_mixed_abstain_rate':float((strong&(pred<0)).sum()/strong.sum()),'actual_near_pure_nonpure_count':int(((labs<0)&~strong).sum()),'near_pure_nonpure_assigned':int(((labs<0)&~strong&(pred>=0)).sum())}
def stat(a):
 x=np.asarray(a);return {'RMS':float(np.sqrt(np.mean(x*x))),'max':float(x.max())}
def main():
 t0=time.monotonic();g=PosedGLB(SRC);assert SHA(SRC)=='debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede';z=np.load(D/'private-geometry-material-roster.npz');P=z['P'];row=z['rows'];dv=z['dev'];ho=z['held'];labs,strong,W=labels_source(g,row)
 r=json.loads((D/'private-discovered-owners.json').read_text())['arms'];train=np.stack([quant(g.parts(only=[OWNER],clip=c,time=f*g.clip_length(c))[0].points[row])for c,f in TRAIN]);summary_a={};labels_map={}
 for a in 'AB':
    rr=r[a];dl=np.asarray(rr['dev_labels']);mods=[(np.asarray(m['R']),np.asarray(m['t']))for m in rr['models']]
    # Evaluate label permutation using development truth only; no transform/assignment refit.
    m0=np.sum((dl>=0)&(dl==labs[dv]));m1=np.sum((dl>=0)&(1-dl==labs[dv]));perm=np.array([0,1])if m0>=m1 else np.array([1,0])
    hl,_=label(P[ho],train[:,ho],mods);dmap=np.where(dl>=0,perm[np.maximum(dl,0)],-1);hmap=np.where(hl>=0,perm[np.maximum(hl,0)],-1)
    labels_map[a]={'dev':dl,'held':hl,'dev_mapped':dmap,'held_mapped':hmap,'perm':perm}
    summary_a[a]={'actual_dev_truth_label_mapping':perm.tolist(),'dev_truth':summary(dmap,labs[dv],strong[dv]),'held_material_truth':summary(hmap,labs[ho],strong[ho]),'unlabeled_fit_receipt':rr['receipt']}
 rows=[];pose_errors={a:[]for a in 'AB'};common_errors={a:[]for a in 'AB'};support={a:np.array([int((labels_map[a]['dev']==k).sum())>=3 for k in (0,1)]) for a in 'AB'};common=(labs[ho]>=0)&(labels_map['A']['held_mapped']==labs[ho])&(labels_map['B']['held_mapped']==labs[ho])&support['A'][np.maximum(labels_map['A']['held'],0)]&support['B'][np.maximum(labels_map['B']['held'],0)];stock=[];roster=[]
 for c,f in TRAIN+HELD:
    t=f*g.clip_length(c);native=g.parts(only=[OWNER],clip=c,time=t)[0].points;stock.append(native[row].astype('<f4'));roster.append({'clip':c,'phase':f,'time':t})
 for c,f in HELD:
    t=f*g.clip_length(c);orig=g.parts(only=[OWNER],clip=c,time=t)[0].points[row];rounded=quant(orig);rec={'clip':c,'phase':f,'actual_source_time_s':float(t),'arms':{}}
    for a in 'AB':
       ll=labels_map[a];pred=np.full((len(ho),3),np.nan)
       for k in (0,1):
          i=dv[ll['dev']==k];q=ll['held']==k
          if len(i)<3:continue # original failure explicitly retained; absent rigid transform, no fabricated result
          R,v=rigid(P[i],rounded[i]);pred[q]=P[ho][q]@R.T+v
       err=np.linalg.norm(pred-orig[ho],axis=1)*1000;pureassigned=(labs[ho]>=0)&(ll['held']>=0);predictable=pureassigned&np.isfinite(err);assert predictable.any();pose_errors[a].append(err[predictable]);common_errors[a].append(err[common]);rec['arms'][a]={'actual_assigned_pure_count':int(pureassigned.sum()),'actual_predictable_assigned_pure_count':int(predictable.sum()),'actual_unsupported_assigned_pure_count':int((pureassigned&~predictable).sum()),'actual_unsupported_dev_cluster_ids':np.flatnonzero(~support[a]).tolist(),'actual_held_pure_material_world_error_mm':stat(err[predictable]),'actual_common_correct_pure_material_world_error_mm':stat(err[common])if common.any()else None}
    rows.append(rec)
 ag={a:{'all_assigned_pure_world_error_mm':stat(np.concatenate(pose_errors[a])),'common_correct_pure_world_error_mm':stat(np.concatenate(common_errors[a]))if common.any()else None}for a in 'AB'};A=summary_a['A']['held_material_truth'];B=summary_a['B']['held_material_truth'];ca=ag['A']['common_correct_pure_world_error_mm'];cb=ag['B']['common_correct_pure_world_error_mm']
 gates={
 'G1_equal_dev_source_observation_and_model_budget':all(r[a]['receipt']['attempted_group_model_hypotheses']==256 and min(r[a]['receipt']['final_assignment_count'])>=20 for a in 'AB'),
 'G2_B_pure_held_owner_correct_and_low_false_assignment':B['pure_correct_rate']>=.95 and B['actual_pure_wrong']<=1,
 'G3_B_strong_mixed_source_abstention':B['strong_mixed_abstain_rate']>=.90,
 'G4_B_fresh_native_pose_held_material_accuracy':B['pure_correct_rate']>=.95 and ag['B']['all_assigned_pure_world_error_mm']['RMS']<=.5 and ag['B']['all_assigned_pure_world_error_mm']['max']<=2,
 'G5_B_meaningful_comparative_increment':B['strong_mixed_abstain_rate']>=A['strong_mixed_abstain_rate']-.05 and (B['pure_correct_rate']>=A['pure_correct_rate']+.05 or (int(common.sum())>=.90*B['actual_pure_count'] and ca is not None and cb['RMS']<=.8*ca['RMS'] and ca['RMS']-cb['RMS']>=.10)),
 }
 out={'scope':'actual source pure owner W truth evaluator only after transforms freeze, known actual native material 3D correspondence; two sector labels only, source no mesh/weights/joints/pivot edits, no RGB detector or collision claim','actual_source_SHA256':SHA(SRC),'arms':summary_a,'actual_held_new_pose_rows':rows,'actual_held_new_pose_aggregate':ag,'common_correct_and_both_predictable_pure_held_material_count':int(common.sum()),'explicit_diagnostic_support_scope':'A insufficient actual dev support means no new-pose prediction for its unsupported cluster; G1 unchanged fails. Other metrics for A supported material only and B independently actual. Recall comparison against unsupported baseline is not both-valid. No candidate changes.','gates_pre_live':gates,'elapsed_s':time.monotonic()-t0}
 (D/'evaluation.json').write_text(json.dumps(out,indent=2)+'\n');np.savez_compressed(D/'private-evaluator-labels.npz',true=labs,strong=strong,**{a+'_dev':labels_map[a]['dev_mapped']for a in 'AB'},**{a+'_held':labels_map[a]['held_mapped']for a in 'AB'})
 np.savez_compressed(D/'private-stock-expect.npz',markers=row,world=stock,held=ho);(D/'stock-roster.json').write_text(json.dumps(roster,indent=2)+'\n')
 print(json.dumps(out,indent=2))
if __name__=='__main__':main()
