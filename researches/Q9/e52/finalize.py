"""Reporting-only saved actual native evidence; no fit/candidate changes."""
from pathlib import Path
import json,hashlib
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parent;load=lambda p:json.loads((D/p).read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
q=load('akane-single-panel-source-qualification.json');e=load('evaluation.json');b=load('build-receipt.json');s=load('stock-native-receipt.json');surf=load('surface-report.json')
orig=s['arms']['T'];assert len(orig['readback'])==5 and orig['rawSleeveT']==1824
r={'question':'Does source rest+diagnostic bend adaptive axial allocation beat uniform existing-ring selection at same actual single-wall budget?','source':'CC0 Akane PC1.1 actual known original source geometry and normalized native skin; diagnostic controls, not creator motion or image reconstruction','source_FBX_SHA256':q['source_original_FBX_SHA256'],'source_standard_GLBSHA256':q['existing_standard_source_GLBSHA256'],'original_protocol_lock_SHA256':sha(D/'protocol-prefreeze.sha256'),'report_only_supplement_lock_SHA256':sha(D/'supplement-prefreeze.sha256'),'actual_candidate_prefreeze_SHA256':sha(D/'actual-candidate-preheld.sha256'),'actual_CPU_held_seal_SHA256':sha(D/'actual-cpu-held-seal.sha256'),'selected_source_T':512,'selected_candidate_T':256,'source_full_sleeve_T':1824,'candidate_full_sleeve_T':1568,'fixed_source_rim_physical_V':64,'eligible_station_sets':b['fixed_35_row_choices'],'native_A_B_exact_same_file':sha(D/'private-A.glb')==sha(D/'private-B.glb'),'scope_contact':'Full CPU includes complete body/inner/jacket with original normalized native weights and full sleeve. New coarse face support is conservative lineage, not exact IDs or collision-free proof. Native stock uses prior standard 3-mesh diagnostic source, no six-influence jacket, no creator textures.','arms':{},'comparative_B':e['B_comparative']}
for a in 'AB':
 o=s['arms'][a];br=b['arms'][a];er=e['arms'][a];assert o['actualMeshes']==orig['actualMeshes']==3 and o['clipTracks']==orig['clipTracks'] and o['rawSleeveT']==1568 and len(o['readback'])==5
 mm=max(z['maxMm']for z in o['readback']);source_mm=max(z['maxMm']for z in orig['readback'])
 gates={**er['gates_pre_live'],'G5_actual_native_stock_readback':max(mm,source_mm)<=.05}
 r['arms'][a]={'candidate_SHA256':br['candidate_SHA256'],'native_stations':br['stations'],'gates':gates,'passes':sum(gates.values()),'total':len(gates),'actual_train_MSE_mm2':br['actual_train_rest_peak_mean_squared_error_mm2'],'actual_patch_physical_topology':br['actual_same_budget_patch_physical_topo'],'actual_full_sleeve_topology':br['full_original_sleeve_preserved_topology'],'native_raw_V':o['rawSleeveV'],'held_mean_correspondence_RMS_mm':er['held_mean_RMS_mm'],'held_max_correspondence_mm':er['held_worst_max_mm'],'held_mean_one_way_nearest_triangle_RMS_mm_reporting_only':float(np.mean([x['arms'][a]['RMS_mm']for x in surf['rows']])),'held_max_one_way_nearest_triangle_mm_reporting_only':max(x['arms'][a]['max_mm']for x in surf['rows']),'worst_change_seam_turn_p95_deg_reporting_only':er['worst_seam_turn_change_p95_deg_reporting'],'actual_native_stock_max_CPU_mm':mm,'actual_native_stock_raw_rows':sum(x['rows']for x in o['readback']),'actual_cpu_source_pair_counts':[x['arms'][a]['actual_context_proper_source_support']['sleeve_self_or_complement']['candidate_actual_count']for x in e['rows']],'ambiguous_possible_inherited_pair_occurrences':er['ambiguous_pair_occurrences'],'unsupported_pair_occurrences':er['unsupported_pair_occurrences']}
r['actual_original_source_proper_counts']=[x['actual_original_pairs']for x in e['rows']]
r['native_source_actual_stock_rows']=sum(x['rows']for x in orig['readback']);r['native_source_actual_stock_max_CPU_mm']=source_mm
r['B_comparative_passes']=sum(r['comparative_B'].values());r['B_comparative_total']=len(r['comparative_B']);r['relative_gain_mm']=r['arms']['A']['held_mean_correspondence_RMS_mm']-r['arms']['B']['held_mean_correspondence_RMS_mm']
im=Image.open(D/'private-stock.png').convert('RGB');assert im.size==(1536,1536);raw=np.array(im).astype(int);diff=[]
for ri in range(6):
 for mode in range(2):
  a=raw[ri*256:(ri+1)*256,(mode*3+1)*256:(mode*3+2)*256];bb=raw[ri*256:(ri+1)*256,(mode*3+2)*256:(mode*3+3)*256]
  z=abs(a-bb);diff.append({'row':ri,'mode':['color','wire'][mode],'different_pixels':int(np.any(z!=0,axis=2).sum()),'max_channel_diff_8bit':int(z.max())})
r['A_B_actual_stock_render_reporting_only']=diff
r['timing_s']={'source_train_physics':load('akane-source-train-contact.json')['elapsed_s'],'build_A':b['arms']['A']['seconds'],'build_B':b['arms']['B']['seconds'],'held_cpu':e['elapsed_s'],'supplement_nearest':surf['elapsed_s']}
r['verdict']='Both 5/5 scoped native reduction; B 1/2 comparative, adaptive selection found the exact same source rows/file as uniform; no claimed superiority.'
(D/'RESULT.json').write_text(json.dumps(r,indent=2)+'\n')
board=Image.new('RGB',(1580,1835),'#edf1f4');d=ImageDraw.Draw(board);f=lambda n:ImageFont.load_default(size=n)
d.text((12,10),'Q9/e52 | CC0 Akane native distal sleeve band: 512 -> 256 triangles',font=f(26),fill='#1d3043')
d.text((12,45),'A uniform / B rest+posed optimum: same rows 0,2,4,6,8; exact same GLB. Diagnostic source colors, not creator texture.',font=f(18),fill='#304354')
for i,l in enumerate(['Original color','A uniform color','B adaptive color','Original wire','A uniform wire','B adaptive wire']):d.text((12+i*258,83),l,font=f(17),fill='#263747')
labels=['Source rest','Held diagnostic Bend90 (0.68s)','Held diagnostic RaiseFlex (0.82s)']
for ri in range(6):
 y=128+ri*280;d.text((12,y-20),labels[ri//2]+' | '+('camera +Z'if ri%2==0 else'second camera -Y'),font=f(15),fill='#263747')
 for ci in range(6):board.paste(im.crop((ci*256,ri*256,(ci+1)*256,(ri+1)*256)),(10+ci*258,y))
d.text((12,1817),'Native 3-mesh stock view omits 6-influence jacket; full CPU contact audit includes it.',font=f(14),fill='#263747')
board.save(D/'actual-stock-board.jpg',quality=94,subsampling=0)
fig,axs=plt.subplots(1,2,figsize=(11.8,4.4),constrained_layout=True)
x=np.arange(3);labels=['Bend60 .47s','Bend90 .68s','RaiseFlex .82s'];held=[rr for rr in e['rows']if rr['held']]
for arm,color,dx in [('A','#527baf',-.18),('B','#db8040',.18)]:
 axs[0].bar(x+dx,[rr['arms'][arm]['RMS_mm']for rr in held],.34,label=arm,color=color)
 axs[1].bar(x+dx,[rr['arms'][arm]['RMS_mm']for rr in surf['rows']],.34,label=arm,color=color)
axs[0].axhline(3,color='#404c56',ls='--',lw=1,label='3mm primary gate')
for a,tit in zip(axs,['Primary: actual material-row correspondence','Supplement: one-way true nearest triangle']):
 a.set_xticks(x,labels);a.set_ylabel('Source RMS (mm)');a.grid(axis='y',alpha=.25);a.legend();a.set_title(tit)
fig.suptitle('Actual source native held diagnostic controls | both same selected rows and exact file')
fig.savefig(D/'actual-held-distance-chart.png',dpi=160);plt.close(fig)
print(json.dumps(r,indent=2))
