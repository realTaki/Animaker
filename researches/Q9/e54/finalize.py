"""Report frozen actual candidate and held measurements. No fit or rerun."""
from pathlib import Path
import json,hashlib
from collections import Counter
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parent;load=lambda p:json.loads((D/p).read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
e=load('evaluation.json');b=load('build-receipt.json');s=load('stock-native-receipt.json');q=load('source-right-leg-qualification.json');src=load('source-loop-qualification.json');par=load('source-equivalence-subset-parity.json');sc=load('source-contact-batched-qualification.json')
r={'question':'Can a narrow native key insertion smooth an actual cyclic Run_Loop right-leg seam while preserving original authored keys and without physical regression?','source':'User-owned actual native Pilot R212 authored animation, not motion capture or ideal target; known original design/rig','source_SHA256':b['source_SHA256'],'candidate_SHA256':b['candidate_SHA256'],'protocol_prefreeze_SHA256':sha(D/'protocol-prefreeze.sha256'),'candidate_preheld_SHA256':sha(D/'candidate-preheld.sha256'),'actual_CPU_held_seal_SHA256':sha(D/'actual-cpu-held-seal.sha256'),'actual_source_subset_broadphase_equivalence':par,'actual_source_full_context_qualification':sc,'actual_native_changed_channel_count':b['changed_channel_count'],'actual_native_original_keys_per_channel':58,'candidate_keys_per_channel':66,'both_native_meshes':34,'original_native_clip_count':b['source_native_animations'],'original_Run_clip_channel_count':b['source_native_clip_channels'],'affected_raw_V':q['actual_affected_raw_V'],'affected_physical_V':q['actual_affected_welded_V'],'affected_source_face_count':q['actual_affected_T'],'all_original_geometry_rig_keys_and_unrelated_channels_exact':True,'native_raw_source_C0_world_regression_max_mm':max(z['actual_native_world_max_difference_mm']for z in e['native_world_regression']),'actual_velocity_metrics':e['velocity_metrics'],'gates':e['gates_pre_live'].copy(),'actual_stock':{},'actual_all_owner_held_proper_pairs':{}}
A,B=e['velocity_metrics']['A'],e['velocity_metrics']['B'];r['actual_seam_RMS_reduction_percent']=100*(1-B['seam_affected_raw_velocity_jump_mm_s']['RMS']/A['seam_affected_raw_velocity_jump_mm_s']['RMS']);r['actual_all_knots_squared_jump_impulse_reduction_percent']=100*(1-B['pooled_knot_squared_jump_RMS2_sum']/A['pooled_knot_squared_jump_RMS2_sum'])
dr=e['actual_deviation_rows'];r['actual_near_seam_max_world_delta_mm']=max(z['actual_affected_delta_mm']['max']for z in dr);r['actual_near_seam_max_target_angle_delta_deg']=max(z['target_angle_delta_deg']for z in dr);r['actual_source_nondegenerate_min_area_ratio']=min(z['min_double_area_ratio_nondegenerate_source']for z in dr);r['actual_source_low_double_area_counts']=sorted(set(z['source_low_double_area']for z in dr));r['actual_new_low_and_orientation_total']=[sum(z['new_low_double_area']for z in dr),sum(z['orientation_nonpositive_count']for z in dr)]
owners={}
for row in e['actual_all_owner_contact_rows']:
 for k,v in row['owners'].items():
  ct=owners.setdefault(k,Counter())
  for a in ['A','B','novel_exact_ids','lost']:ct[a]+=v[a]
r['actual_all_owner_held_proper_pairs']={k:dict(v)for k,v in owners.items()}
r['actual_total_novel_pair_occurrences']=sum(v['novel_exact_ids']for v in owners.values());r['actual_total_lost_pair_occurrences']=sum(v['lost']for v in owners.values())
roster=load('stock-roster.json')
for a,o in s['arms'].items():
 assert len(o['readback'])==len(roster)==13 and all(x['rows']==60837 and x['label']==p['label']for x,p in zip(o['readback'],roster))
 r['actual_stock'][a]={'native_meshes':o['actualMeshes'],'native_leg_raw_V':o['rawLegV'],'native_leg_T':o['rawLegT'],'native_clip_count':len(o['clipTracks']),'native_Run_channel_count':o['clipTracks']['Run_Loop'],'rows_read':sum(x['rows']for x in o['readback']),'max_CPU_difference_mm':max(x['maxMm']for x in o['readback']),'max_native_wrap_time_error_s':max(abs(x['native_sample_t']-x['actual_action_wrapped_time'])for x in o['readback'])}
r['gates']['G6_actual_stock_GLTF_native_LoopRepeat_and_positions']=s['arms']['A']['clipTracks']==s['arms']['B']['clipTracks'] and all(v['native_meshes']==34 and v['native_leg_T']==101749 and v['native_clip_count']==29 and v['max_CPU_difference_mm']<=.05 and v['max_native_wrap_time_error_s']<=1e-6 for v in r['actual_stock'].values())
r['passes']=sum(r['gates'].values());r['total']=len(r['gates']);r['verdict']='5/6 strict reject: genuine 90% measured local seam smoothing and no larger sampled kink or geometry regression, but novel exact physical contacts on source-relative held states.'
r['timing_s']={'actual_source_derivative_scout':src['elapsed_s'],'actual_original_base_timeout_approx':90,'actual_512_subset_equivalence':par['elapsed_s'],'actual_full_source_3_context_states_batched':sc['elapsed_s'],'actual_native_build':b['build_s'],'actual_held_CPU':e['elapsed_s']}
r['native_file_bytes']={'source':b['source_bytes'],'candidate':b['candidate_bytes']}
(D/'RESULT.json').write_text(json.dumps(r,indent=2)+'\n')
# Source-derived actual native screenshot panels, no rerender; ordinary wrap frames.
im=Image.open(D/'private-stock.png').convert('RGB');assert im.size==(1920,960)
board=Image.new('RGB',(1960,1180),'#edf1f4');d=ImageDraw.Draw(board);f=lambda n:ImageFont.load_default(size=n)
d.text((14,11),'Q9/e54 | Native Pilot Run loop seam: four right-leg rotations only',font=f(30),fill='#223344')
d.text((14,50),'Original A vs 8 added near-seam native keys/channel B. Every original key exact. True held native LoopRepeat readback.',font=f(20),fill='#304354')
for i,title in enumerate(['A original whole','B candidate whole','A original side','B candidate side','A original clay','B candidate clay']):d.text((16+i*326,88),title,font=f(17),fill='#304354')
labels=['Incoming held t = 0.624474s','True wrap seam t = 0s','Outgoing held t = 0.005526s']
for y in range(3):
 by=135+y*340;d.text((16,by-23),labels[y],font=f(17),fill='#304354')
 for x in range(6):board.paste(im.crop((x*320,y*320,(x+1)*320,(y+1)*320)),(9+x*326,by))
d.text((16,1155),'Actual ordinary stock views look very similar at these milliseconds; measured velocity is the main evidence. Strict contacts reject B.',font=f(15),fill='#394b5b')
board.save(D/'actual-stock-board.jpg',quality=94,subsampling=0)
# Actual source census + fixed native measured velocity. Wrap axis signed from seam.
T=float(src['clips']['Run_Loop']['duration_s']);ordered=sorted(e['knot_rows'],key=lambda x:x['t'] if x['t']<T/2 else x['t']-T)
xs=np.array([1000*(z['t'] if z['t']<T/2 else z['t']-T)for z in ordered])
fig,axs=plt.subplots(1,3,figsize=(15.6,4.4),constrained_layout=True)
c=list(src['clips']);axs[0].bar(range(len(c)),[src['clips'][k]['actual_full_world_seam_velocity_jump_RMS_mm_s']for k in c],color=['#a6b2c2']*4+['#527baf','#a6b2c2']);axs[0].set_xticks(range(len(c)),[k.replace('_Loop','')for k in c],rotation=25);axs[0].set_title('Actual original source loops only\nall native world points');axs[0].set_ylabel('Seam velocity jump RMS (mm/s)')
for a,col in [('A','#527baf'),('B','#db8040')]:
 axs[1].plot(xs,[z['arms'][a]['velocity_jump_mm_s']['RMS']for z in ordered],marker='o',color=col,label=a)
axs[1].axvline(0,color='#999999',ls='--');axs[1].set_title('Actual right leg affected velocity jumps\nall same seam/new/original neighboring knot times');axs[1].set_xlabel('Time relative to seam (ms)');axs[1].set_ylabel('One-sided jump RMS (mm/s)');axs[1].legend()
rows=e['actual_all_owner_contact_rows'];xx=np.arange(len(rows))
ax=axs[2];ax.bar(xx,[v['owners'].get('Legs_self_or_complement',{}).get('novel_exact_ids',0)for v in rows],label='Leg self/complement',color='#b05e57');ax.bar(xx,[v['owners'].get('Coat/0',{}).get('novel_exact_ids',0)for v in rows],bottom=[v['owners'].get('Legs_self_or_complement',{}).get('novel_exact_ids',0)for v in rows],label='Coat',color='#e4ac65');ax.set_xticks(xx,[v['label'].replace('_',' ')for v in rows],rotation=45,ha='right');ax.set_title('Actual held novel exact source pair IDs\n98 occurrences (source already intersected)');ax.set_ylabel('Novel proper pair occurrences');ax.legend(fontsize=9)
for ax in axs:ax.grid(axis='y',alpha=.25)
fig.suptitle('True original native motion: 90.13% local seam RMS drop, but physical held gate fails')
fig.savefig(D/'actual-seam-velocity-contact-chart.png',dpi=170);plt.close(fig)
print(json.dumps(r,indent=2))
