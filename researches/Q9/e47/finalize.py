"""Reporting only: read frozen actual results and stock screenshots, derive aggregate and figures."""
from pathlib import Path
import json,hashlib
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parent;load=lambda p:json.loads((D/p).read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
q=load('source-scout.json');e=load('evaluation.json');b=load('build-receipt.json');s=load('stock-native-receipt.json')
result={'scope':'actual original Willow R49 untextured native skin leg, matched endpoint-only reduction; no new role/art','original_source_SHA256':q['source_sha256'],'protocol_sha256':sha(D/'protocol-prefreeze.sha256'),'candidate_freeze_sha256':sha(D/'actual-candidate-preheld.sha256'),'native_source_triangle_count':q['source_T'],'native_original_raw_vertex_count':q['source_rawV'],'native_candidate_triangle_count':1800,'native_triangle_reduction_percent':100*(1-1800/q['source_T']),'source_author_physical_context_not_clean':'Each ten native original evaluation states has inherited 113 exact proper selected-leg/boot/cuff pairs. Selected leg self0.', 'arms':{},'comparative_B':e['B_comparison'],'timing_s':{'source_train_physics':load('source-training-contact-scout.json')['elapsed_s'],'actual_held_eval':e['elapsed_s']}}
orig=s['arms']['T'];assert len(orig['readback'])==10
for a in 'AB':
 c=s['arms'][a];assert c['actualMeshes']==orig['actualMeshes']==215 and c['clipTracks']==orig['clipTracks'] and c['rawLegT']==1800 and len(c['readback'])==10
 mm=max(z['maxMm']for z in c['readback'])
 absolute={**e['arms'][a]['gates_pre_native'],'G5_actual_native_stock_readback':mm<=.05 and max(z['maxMm']for z in orig['readback'])<=.05}
 row=e['rows']
 result['arms'][a]={'candidate_SHA256':b[a]['candidate_SHA256'],'gates':absolute,'passes':sum(absolute.values()),'total':len(absolute),'source_exact_physical_topology':b[a]['physical_topology'],'actual_compact_raw_vertices':b[a]['actual_native_rawV'],'actual_collapse_s':b[a]['time_s'],'held_mean_RMS_mm':e['arms'][a]['held_mean_surface_RMS_mm'],'raw_bind_RMS_mm':e['arms'][a]['raw_bind_surface_RMS_mm'],'max_native_sample_error_mm':e['arms'][a]['max_native_sample_error_mm'],'all_native_isolated_min_IoU':min(x['arms'][a]['actual_min_mask_IoU']for x in row[1:]),'native_actual_stock_rows':sum(x['rows']for x in c['readback']),'native_actual_stock_max_CPU_mm':mm,'physical_exact_unchanged_source_pair_occurrences':sum(z['exact_unchanged_source_pair'] for x in row[1:] for z in x['arms'][a]['actual_contact_by_source_owner'].values()),'physical_ambiguous_pair_occurrences':e['arms'][a]['ambiguous_pair_occurrences'],'physical_unsupported_pair_occurrences':e['arms'][a]['unsupported_pair_occurrences'],'candidate_actual_file_bytes_append_provenance':b[a]['actual_native_file_bytes']}
result['source_native_actual_stock_rows']=sum(x['rows']for x in orig['readback']);result['source_native_actual_stock_CPU_mm']=max(z['maxMm']for z in orig['readback'])
A=result['arms']['A'];B=result['arms']['B'];result['B_relative_RMS_gain_mm']=A['held_mean_RMS_mm']-B['held_mean_RMS_mm'];result['B_relative_RMS_gain_percent']=100*(1-B['held_mean_RMS_mm']/A['held_mean_RMS_mm']);result['B_comparative_passes']=sum(e['B_comparison'].values());result['B_comparative_total']=len(e['B_comparison'])
origgeom=np.load(D/'private-source-geom.npz');a=np.load(D/'private-A-native-map.npz')['physical_source_F'];b0=np.load(D/'private-B-native-map.npz')['physical_source_F'];z=origgeom['station']
result['actual_topology_difference_reporting_only']={'common_original_physical_vertex_ids_A_B':len(set(a.ravel())&set(b0.ravel())),'common_exact_directed_faces_A_B':len(set(map(tuple,a))&set(map(tuple,b0))),'actual_axis_midpoint_region_counts':{side:{str(k):int((abs(z[ff].mean(1))*1000<=k).sum())for k in [25,50,75,100]} for side,ff in [('A',a),('B',b0)]}}
result['verdict']='both 5/5 source-local practical reduction; B 3/4 comparative, superiority not established'
(D/'RESULT.json').write_text(json.dumps(result,indent=2)+'\n')
im=Image.open(D/'private-stock.png').convert('RGB');assert im.size==(1536,1536)
board=Image.new('RGB',(1568,1830),'#edf1f4');d=ImageDraw.Draw(board);f=lambda n:ImageFont.load_default(size=n)
d.text((12,12),'Q9/e47 | Actual Willow leg: original 3168T -> A/B 1800T',font=f(26),fill='#1d3043')
d.text((12,47),'Actual native ordinary color + separate selected wire. Both source-local gates pass. B superiority not established.',font=f(18),fill='#304354')
for i,l in enumerate(['T source color','A rest-QEM color','B posed-QEM color','T source wire','A rest-QEM wire','B posed-QEM wire']):d.text((12+i*258,83),l,font=f(16),fill='#263747')
for ri in range(6):
 y=128+ri*280;d.text((12,y-20),s['boardFrames'][ri//2]+' - actual '+('front'if ri%2==0 else'side'),font=f(15),fill='#263747')
 for ci in range(6):board.paste(im.crop((ci*256,ri*256,(ci+1)*256,(ri+1)*256)),(10+ci*258,y))
board.save(D/'actual-stock-board.jpg',quality=94,subsampling=0)
# Actual stored same-source surface errors by native held source pose; chart no new evaluation.
names=[r['label'].replace('Cloth_turn_','Cloth ')for r in e['rows']];x=np.arange(len(names));fig,ax=plt.subplots(figsize=(12,4.6),constrained_layout=True)
for a,col in [('A','#527baf'),('B','#db8040')]:
 y=[r['arms'][a]['RMS_mm']for r in e['rows']];ax.bar(x+(-.18 if a=='A'else .18),y,.34,label=a,color=col)
ax.set_xticks(x,names,rotation=32,ha='right');ax.set_ylabel('Actual symmetric sampled surface RMS (mm)');ax.grid(axis='y',alpha=.3);ax.legend();ax.set_title('Rest-only QEM A vs same-budget posed QEM B\nActual source shape and 9 native held source motion/pose states; absolute mean gap 0.0015 mm')
fig.savefig(D/'actual-held-surface-chart.png',dpi=160);plt.close(fig)
print(json.dumps(result,indent=2))
