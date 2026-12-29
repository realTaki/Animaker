"""Report frozen actual source/evaluator/candidates, no fit or rerun."""
from pathlib import Path
import json,hashlib
from collections import Counter
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parent;load=lambda p:json.loads((D/p).read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
q=load('source-qualification.json');frame=load('source-frame-bound.json');e=load('evaluation.json');b=load('build-receipt.json');tr=load('target-receipt.json');s=load('stock-native-receipt.json');p=load('source-context-qualification.json');par=load('source-equivalent-contact-parity.json');roster=load('stock-roster.json')
r={'question':'Does actual pose-aware neutral parent-frame reflection improve known-source bilateral arm additive steering against static actual rest-frame reflection?','source_SHA256':q['source_SHA256'],'controlled_T_SHA256':tr['target_native_SHA256'],'protocol_prefreeze_SHA256':sha(D/'protocol-prefreeze.sha256'),'candidate_preheld_SHA256':sha(D/'candidate-preheld.sha256'),'target_preheld_SHA256':sha(D/'actual-target-preheld.sha256'),'held_CPU_SHA256':sha(D/'actual-cpu-held-seal.sha256'),'source_qualification':q,'source_actual_frame_bound':frame,'source_input_context_physics':p,'source_exact_batched_subset_parity':par,'scope':'Actual paired author native original Pilot Helm_Left/Right, neutral Helm_Loop. A/B only eight bilateral arm local additive tracks; nonarm exact common neutral. Controlled evaluator T genuine original author Right 8 local channels on same neutral45, not full Right. Original full Right is separately descriptive. No author target arrays in candidate math. No ideal or motion-capture claim.','arms':{},'B_comparative':e['B_comparative'],'actual_native_stock':{}}
for a,x in s['arms'].items():
 assert len(x['readback'])==6 and all(v['label']==t['label']for v,t in zip(x['readback'],roster))
 r['actual_native_stock'][a]={'native_meshes':x['actualMeshes'],'clip_count':len(x['clipTracks']),'original_full_Right_tracks':x['clipTracks']['Helm_Right'],'appended_clip_tracks':x['clipTracks']['e60_controlled_reflect'],'actual_scored_clip':x['actual_scored_clip'],'native_owner_rows':x['nativeOwners'],'actual_rows_read':sum(v['rows']for rr in x['readback']for v in rr['owners'].values()),'max_CPU_difference_mm':max(v['maxMm']for rr in x['readback']for v in rr['owners'].values())}
common=s['arms']['T']['clipTracks'];live=all(v['clipTracks']==common for v in s['arms'].values())and all(v['native_meshes']==34 and v['clip_count']==30 and v['appended_clip_tracks']==53 and v['actual_rows_read']==6*63262 and v['max_CPU_difference_mm']<=.05 for v in r['actual_native_stock'].values())
for a in 'AB':
 rows=[z['arms'][a]for z in e['rows']];ar=e['arms'][a];gates={**ar['gates_pre_live'],'G5_actual_native_stock_readback':live}
 counts={}
 for x in rows:
  for k,v in x['source_relative_proper_contact'].items():
   ct=counts.setdefault(k,Counter())
   for j in ['T','candidate','novel_exact_ids','lost']:ct[j]+=v[j]
 r['arms'][a]={'candidate_SHA256':b['arms'][a]['candidate_SHA256'],'gates':gates,'passes':sum(gates.values()),'total':len(gates),'mean_held_native_affected_world_RMS_mm':ar['mean_held_world_RMS_mm'],'mean_held_local_angle_RMS_deg':ar['mean_held_angle_RMS_deg'],'worst_held_native_world_max_mm':max(x['affected_raw_world_error_mm']['max']for x in rows),'worst_held_local_angle_max_deg':max(x['angular_error_deg']['max']for x in rows),'worst_actual_min_area_ratio_to_controlled_target':min(v['min_area_ratio']for x in rows for v in x['owners_shape'].values()),'new_low_area_count':sum(v['new_low_area']for x in rows for v in x['owners_shape'].values()),'new_nonpositive_orientation':sum(v['nonpositive_orientation']for x in rows for v in x['owners_shape'].values()),'actual_proper_pair_occurrences_by_owner':{k:dict(v)for k,v in counts.items()},'total_proper_pair_occurrences':{j:sum(v[j]for v in counts.values())for j in ['T','candidate','novel_exact_ids','lost']}}
A,B=r['arms']['A'],r['arms']['B'];r['B_mean_world_RMS_gain_mm']=A['mean_held_native_affected_world_RMS_mm']-B['mean_held_native_affected_world_RMS_mm'];r['B_mean_world_RMS_gain_percent']=100*(1-B['mean_held_native_affected_world_RMS_mm']/A['mean_held_native_affected_world_RMS_mm']);r['B_mean_angular_RMS_gain_deg']=A['mean_held_local_angle_RMS_deg']-B['mean_held_local_angle_RMS_deg'];r['B_comparative_passes']=sum(r['B_comparative'].values());r['B_comparative_total']=len(r['B_comparative'])
r['full_Right_vs_controlled_T_context_difference_reporting_only']={k:float(np.mean([x['original_author_full_Right_vs_controlled_target_reporting_only'][k]['RMS']for x in e['rows']]))for k in ['affected_world_mm','all_raw_world_mm']}
r['verdict']='Both 4/5 absolute (strict exact source-relative contacts fail), B 1/3 comparative: dynamic neutral-frame reflection has no meaningful advantage over competent static rest reflection on this mostly symmetric actual native source.'
r['timing_s']={'source_only_full_context_two_states':sum(x['seconds']for x in p['rows']),'build_A':b['arms']['A']['seconds'],'build_B':b['arms']['B']['seconds'],'actual_held_CPU':e['elapsed_s']}
(D/'RESULT.json').write_text(json.dumps(r,indent=2)+'\n')
im=Image.open(D/'private-stock.png').convert('RGB');assert im.size==(1280,1920)
board=Image.new('RGB',(1322,2220),'#edf1f4');d=ImageDraw.Draw(board);f=lambda n:ImageFont.load_default(size=n)
d.text((13,12),'Q9/e60 | Actual native Pilot steering reflection',font=f(27),fill='#1d3043')
d.text((13,46),'Original full Right (descriptive) vs controlled Right arms / neutral other channels T, A static and B pose-aware.',font=f(17),fill='#304354')
d.text((13,71),'Both actual native arm predictions look close to T; B has no meaningful gain and both fail strict contact.',font=f(17),fill='#304354')
for i,l in enumerate(['Full Right (descriptive)','T controlled author arms','A static rest mirror','B neutral pose mirror']):d.text((13+i*326,106),l,font=f(17),fill='#263747')
fidx=[1,3,4]
for ri in range(6):
 y=150+ri*340;t=roster[fidx[ri//2]]['time'];d.text((13,y-21),f'Actual held t = {t:.6f}s | '+('whole native role'if ri%2==0 else'upper-body oblique'),font=f(16),fill='#263747')
 for ci in range(4):board.paste(im.crop((ci*320,ri*320,(ci+1)*320,(ri+1)*320)),(9+ci*326,y))
d.text((13,2190),'Actual full native source is not the controlled evaluator; 45 nonarm channels intentionally neutral in T/A/B. Native 34 owners.',font=f(15),fill='#263747')
board.save(D/'actual-stock-board.jpg',quality=93,subsampling=0)
fig,axs=plt.subplots(1,3,figsize=(15.5,4.4),constrained_layout=True);rows=e['rows'];x=np.arange(len(rows));labels=[f'{z["time"]:.3f}s'for z in rows]
for arm,color,dx in [('A','#527baf',-.18),('B','#db8040',.18)]:
 axs[0].bar(x+dx,[z['arms'][arm]['affected_raw_world_error_mm']['RMS']for z in rows],.35,color=color,label=arm)
 axs[1].bar(x+dx,[z['arms'][arm]['angular_error_deg']['RMS']for z in rows],.35,color=color,label=arm)
 axs[2].bar(x+dx,[sum(v['novel_exact_ids']for v in z['arms'][arm]['source_relative_proper_contact'].values())for z in rows],.35,color=color,label=arm)
for ax,title,y in zip(axs,['Actual affected world points','Actual 8 selected local rotations','New exact proper pair IDs vs T'],['Controlled T source RMS (mm)','Author target RMS (degrees)','Novel occurrences']):
 ax.set_xticks(x,labels);ax.set_ylabel(y);ax.set_title(title);ax.grid(axis='y',alpha=.25);ax.legend()
fig.suptitle('Actual held source: A 0.723095mm vs B 0.722696mm, near-zero gain; strict contacts fail both')
fig.savefig(D/'actual-held-reflection-chart.png',dpi=170);plt.close(fig)
print(json.dumps(r,indent=2))
