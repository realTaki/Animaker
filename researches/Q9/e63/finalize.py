"""Actual frozen result and figures only, no rerun or changed candidate."""
from pathlib import Path
import hashlib,json
from collections import Counter
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parent;load=lambda p:json.loads((D/p).read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
q=load('source-phase-map-corrected.json');e=load('evaluation.json');b=load('build-receipt.json');s=load('stock-native-receipt.json');source=load('source-contact-qualification.json');roster=load('stock-roster.json');sc=load('source-sole-corrected.json')
r={'question':'Does actual source-only low-band-exit/swing phase initialization improve same-rate native Walk→Run smoothstep crossfade vs same normalized initial phase?','source_SHA256':b['source_SHA256'],'protocol_prefreeze_SHA256':sha(D/'protocol-prefreeze.sha256'),'candidate_preheld_SHA256':sha(D/'candidate-preheld.sha256'),'actual_CPU_held_SHA256':sha(D/'actual-cpu-held-seal.sha256'),'scope':'Actual native user-owned Pilot authored source loops, in-place, no author transition or measured external ground truth. Corrected real source outsole material points, virtual floor/conveyor proxy, source-union exact physical lower-leg scope with all original native context. No whole scene physical or ideal foot lock claim.','source_sole_correction':sc,'actual_corrected_source_phase_map':q,'source_physical_qualification':source,'source_equivalent_subset_parity':load('source-equivalent-parity.json'),'arms':{},'B_comparative':e['B_comparative']}
live=all(len(s['arms'][a]['readback'])==12 and s['arms'][a]['actualMeshes']==34 and s['arms'][a]['rawLegV']==60837 and s['arms'][a]['rawLegT']==101749 and len(s['arms'][a]['clipTracks'])==33 and all(s['arms'][a]['clipTracks'][f'e63_walk_run_{i}']==53 for i in range(4))and all(z['label']==t['label']and z['rows']==60837 and abs(z['actual_time']-t['time'])<1e-8 for z,t in zip(s['arms'][a]['readback'],roster)) and max(z['maxMm']for z in s['arms'][a]['readback'])<=.05 for a in 'AB')and s['arms']['A']['clipTracks']==s['arms']['B']['clipTracks']
for a in 'AB':
 er=e['arms'][a];st=s['arms'][a];gates={**er['gates_pre_live'],'G6_actual_native_stock_full_leg_readback':live}
 by={}
 for x in e['rows']:
  for n,v in x['arms'][a]['actual_mid_exact_source_union_proper_pairs'].items():
   ct=by.setdefault(n,Counter())
   for k in ['source_Walk','source_Run','source_union','candidate','novel_exact_ids_vs_source_union']:ct[k]+=v[k]
 r['arms'][a]={**{k:v for k,v in er.items()if k!='gates_pre_live'},'gates':gates,'passes':sum(gates.values()),'total':len(gates),'candidate_SHA256':b['arms'][a]['candidate_SHA256'],'actual_initial_Run_phases':[x['actual_run_start_phase']for x in b['arms'][a]['actual_new_clips']],'actual_full_native_endpoint_source_world_max_mm':max(max(x['arms'][a]['actual_full_endpoint_source_world_delta_mm'])for x in e['rows']),'actual_native_stock_read_rows':sum(x['rows']for x in st['readback']),'actual_native_stock_CPU_error_max_mm':max(x['maxMm']for x in st['readback']),'actual_native_stock_meshes':st['actualMeshes'],'actual_native_stock_original_plus_transition_clip_count':len(st['clipTracks']),'actual_mid_proper_pairs_by_owner':{k:dict(v)for k,v in by.items()}}
A,B=r['arms']['A'],r['arms']['B'];r['B_comparative_passes']=sum(r['B_comparative'].values());r['B_comparative_total']=len(r['B_comparative']);r['B_actual_virtual_conveyor_RMS_reduction_percent']=100*(1-B['pooled_actual_conveyor_XZ_residual_mm_s']['RMS']/A['pooled_actual_conveyor_XZ_residual_mm_s']['RMS']);r['B_actual_virtual_conveyor_RMS_reduction_mm_s']=A['pooled_actual_conveyor_XZ_residual_mm_s']['RMS']-B['pooled_actual_conveyor_XZ_residual_mm_s']['RMS'];r['actual_held_comparable_start_indices']=e['comparable_start_indices']
r['verdict']='B 4/4 comparative, both absolute 2/6 strict reject: strong actual source-proxy coordination/contact-occurrence improvement, still serious floor-proxy/source-envelope/boundary/residual and novel physical failures.'
r['timing_s']={'source_original_dev':load('source-cycle-dev.json')['elapsed_s'],'corrected_source_dev':load('source-cycle-dev-corrected.json')['elapsed_s'],'source_two_context_states':sum(x['seconds']for x in source['rows']),'build_A':b['arms']['A']['seconds'],'build_B':b['arms']['B']['seconds'],'actual_held_CPU':e['elapsed_s']}
(D/'RESULT.json').write_text(json.dumps(r,indent=2)+'\n')
im=Image.open(D/'private-stock.png').convert('RGB');assert im.size==(1280,1280)
board=Image.new('RGB',(1322,1540),'#edf1f4');d=ImageDraw.Draw(board);f=lambda n:ImageFont.load_default(size=n)
d.text((13,11),'Q9/e63 | Actual native Walk to Run phase alignment',font=f(26),fill='#1d3043')
d.text((13,46),'A same initial normalized phase vs B source-observed robust EXIT/swing initial phase. Same native-rate .20s crossfade.',font=f(16),fill='#304354')
d.text((13,72),'Actual midpoint material views, no ground scene; both strict reject despite measured B coordination benefit.',font=f(16),fill='#304354')
for i,l in enumerate(['A same phase whole','B phase map whole','A same phase side','B phase map side']):d.text((13+i*326,105),l,font=f(17),fill='#263747')
for ri,row in enumerate(e['rows']):
 y=153+ri*340
 a=row['arms']['A'];bb=row['arms']['B'];d.text((13,y-21),f'Start {row["start_index"]}: Walk {row["source_walk_start_phase"]:.4f} | A Run {a["source_Run_start_phase"]:.4f} / B Run {bb["source_Run_start_phase"]:.4f}',font=f(16),fill='#263747')
 for ci in range(4):board.paste(im.crop((ci*320,ri*320,(ci+1)*320,(ri+1)*320)),(9+ci*326,y))
d.text((13,1515),'At starts 1 and 3, B preserves a recognizable extended stride; at 0 and 2 the actual depth/support proxy remains invalid.',font=f(15),fill='#263747')
board.save(D/'actual-stock-board.jpg',quality=94,subsampling=0)
fig,axs=plt.subplots(1,3,figsize=(14,4.2),constrained_layout=True);x=np.arange(4);rows=e['rows']
for a,col,dx in [('A','#527baf',-.18),('B','#db8040',.18)]:
 axs[0].bar(x+dx,[r['arms'][a]['actual_conveyor_XZ_residual_mm_s']['RMS']for r in rows],.35,color=col,label=a)
 axs[1].bar(x+dx,[r['arms'][a]['max_below_actual_source_min_envelope_mm']for r in rows],.35,color=col,label=a)
 axs[2].bar(x+dx,[sum(v['novel_exact_ids_vs_source_union']for v in r['arms'][a]['actual_mid_exact_source_union_proper_pairs'].values())for r in rows],.35,color=col,label=a)
for ax,t,y in zip(axs,['Actual persistent material conveyor residual','Actual underside source-envelope failure','Actual exact novel source-union pair occurrences'],['XZ proxy RMS (mm/s)','Max below source input min Y (mm)','Novel proper pairs']):
 ax.set_xticks(x,[f'Start {i}'for i in x]);ax.set_title(t,fontsize=12);ax.set_ylabel(y);ax.grid(axis='y',alpha=.25);ax.legend()
axs[0].axhline(400,color='#535252',ls='--',lw=1);axs[1].axhline(2,color='#535252',ls='--',lw=1)
fig.suptitle(f'Actual comparative 4/4: pooled proxy residual {A["pooled_actual_conveyor_XZ_residual_mm_s"]["RMS"]:.1f} to {B["pooled_actual_conveyor_XZ_residual_mm_s"]["RMS"]:.1f} mm/s; strict physical and depth fail')
fig.savefig(D/'actual-held-contact-metrics.png',dpi=170);plt.close(fig)
# Actual frozen dense true candidate and component-source p05 trajectories; compare A/B support timing by source proxy.
z=np.load(D/'private-dense-sole-p05.npz');t=z['times']*1000;fig,axs=plt.subplots(4,2,figsize=(10,10),sharex=True,constrained_layout=True)
for i,row in enumerate(rows):
 for j,a in enumerate('AB'):
  ax=axs[i,j];yy=z[f'{i}_{a}_p05'];ww=z[f'{i}_{a}_source_Walk_p05'];rr=z[f'{i}_{a}_source_Run_p05'];mn=np.minimum(ww,rr)
  for side,k,col in [('L',0,'#527baf'),('R',1,'#db8040')]:
   ax.plot(t,yy[:,k],color=col,label=f'{side} actual candidate',lw=1.8);ax.plot(t,mn[:,k],color=col,ls=':',alpha=.8,label=f'{side} source component p05 min')
  ax.axhline(q['source_floor_proxy_mm'],ls='--',color='#47633d',lw=1);ax.set_title(f'Start {i} {a} | Run phase {row["arms"][a]["source_Run_start_phase"]:.3f}',fontsize=11);ax.grid(alpha=.2);ax.set_ylabel('Actual sole p05 Y (mm)')
  if i==3:ax.set_xlabel('Actual blend time (ms)')
axs[0,0].legend(fontsize=7,loc='best');fig.suptitle('Actual native dense material sole trajectories | dashed virtual floor proxy, not measured physical ground')
fig.savefig(D/'actual-held-sole-trajectories.png',dpi=150);plt.close(fig)
print(json.dumps(r,indent=2))
