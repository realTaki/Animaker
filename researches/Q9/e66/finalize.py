"""Reporting only. Frozen geometry/scores untouched."""
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent
d=json.loads((D/'evaluation.json').read_text());stock=json.loads((D/'stock-native-receipt.json').read_text());m=json.loads((D/'mechanism-diagnostic.json').read_text())
mx=max(x['maxMm']for a in stock['arms'].values()for x in a['readback']);g7=stock['three']=='179' and mx<=.05 and all(a['rawV']==9807 and a['triangles']==16704 and a['joints']==60 and a['morphCount']==98 and len(a['clips'])==5 and len(a['readback'])==6 and a['clips']['e66_mapped_guard']==38+i for i,a in enumerate(stock['arms'].values()))
gates=dict(d['gates_pre_live']);gates['G7_actual_stock_native_all_rows']=bool(g7)
A=d['strong_actual_mean_max_roll_gradient_deg_per_forearm']['A'];B=d['strong_actual_mean_max_roll_gradient_deg_per_forearm']['B'];rows=d['rows'];result={'question':'Can one fixed half-axial rotation on an existing weighted native forearm twist helper improve real measured torsion distribution while retaining native custody and source-relative physical quality?', 'status':'strict reject'if not all(gates.values())else 'scoped pass','strict_gates':gates,'passed_count':sum(gates.values()),'total_gate_count':len(gates),'genuine_source_scope':'CC0 SiroinoSotai PC original native copy, 16,704T/8421 physical/9807 raw; previously approved actual Pilot Guard mapped diagnostic, not authored Siroino/captured motion; source raw private; no ideal motion target','strong_curve_held_count':d['strong_twist_held_count'],'strong_mean_max_material_roll_gradient_deg_per_normalized_forearm':{'A':A,'B':B,'reduction_pct':100*(1-B/A)},'actual_held_proper_totals':{a:sum(r[a]['whole_strict_proper_count']for r in rows)for a in 'AB'},'actual_novel_proper_pair_occurrences':sum(r['B']['novel_proper_ids_vs_A']for r in rows),'actual_lost_proper_pair_occurrences':sum(r['B']['lost_proper_ids_vs_A']for r in rows),'actual_novel_pair_unique':m['novel_pair_ids'],'actual_new_small_faces_occurrences':sum(r['B']['new_lt25_area_faces_vs_A']for r in rows),'actual_new_small_faces_unique':m['new_area_lt25_face_ids'],'actual_large_turn_occurrences':sum(r['B']['affected_face_turn_gt90_count_vs_A']for r in rows),'actual_native_stock_max_world_mm':mx,'actual_native_half_twist_max_interpolation_angle_deg':max(r['B']['B_exact_half_twist_native_interpolation_error_deg']for r in rows),'source_only_qualification_elapsed_s':json.loads((D/'source-qualification.json').read_text())['elapsed_s'],'source_full_proper_qualification_elapsed_s':json.loads((D/'source-contacts.json').read_text())['elapsed_s'],'original_held_evaluation_elapsed_s':json.loads((D/'evaluation-original-scientific.json').read_text())['elapsed_s'],'reporting_only_eval_elapsed_s':d['elapsed_s'],'claim':'Clear source-specific rotation redistribution and overall affected edge-strain improvement in strong poses, but strict local physical failure at original elbow-side pair and wrist folds; do not adopt a fixed-half helper by default.'}
(D/'RESULT.json').write_text(json.dumps(result,indent=2)+'\n')
# Crop actual native ordinary/clay source arm panels without unrelated bare-body context. Actual source render pixels unchanged within each crop.
im=Image.open(D/'private-stock.png').convert('RGB');cell=340;hh=148
font='/usr/share/fonts/opentype/urw-base35/NimbusSans-Regular.otf';bold='/usr/share/fonts/opentype/urw-base35/NimbusSans-Bold.otf';F=lambda sz,b=False:ImageFont.truetype(bold if b else font,sz)
out=Image.new('RGB',(4*cell+40,110+3*(hh+42)),(241,241,238));draw=ImageDraw.Draw(out);draw.text((20,12),'Q9/e66 | Actual existing forearm helper: fixed vs half distal twist',font=F(27,1),fill=(25,29,37));draw.text((20,46),'Same 16,704T, native weights, rig and real mapped motion. Cropped actual source arm; material + gray oblique.',font=F(18),fill=(55,60,70))
for j,label in enumerate(['A fixed | stock','A fixed | gray oblique','B half twist | stock','B half twist | gray oblique']):
 draw.text((20+j*cell+8,85),label,font=F(19,1),fill=(35,42,48))
for i,ri in enumerate(stock['boardIndices']):
 r=rows[ri];y=110+i*(hh+42);lo=[92,100,100][i];hi=lo+hh
 for j in range(4):out.paste(im.crop((j*cell,i*cell+lo,(j+1)*cell,i*cell+hi)),(20+j*cell,y))
 label=f"phase {r['phase']:.2f} | native distal axial {r['source_native_axial_deg']:+.1f}° | max roll gradient {r['A']['max_abs_roll_gradient_deg_per_forearm']:.1f} → {r['B']['max_abs_roll_gradient_deg_per_forearm']:.1f}° | exact proper {r['A']['whole_strict_proper_count']} → {r['B']['whole_strict_proper_count']} (new {r['B']['novel_proper_ids_vs_A']})"
 draw.text((25,y+hh+4),label,font=F(17),fill=(52,57,64))
out.save(D/'actual-stock-board.jpg',quality=94)
# Numeric chart only, no raw donor data.
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axs=plt.subplots(1,3,figsize=(13.3,4.1),dpi=145)
x=np.arange(len(rows));labels=[str(r['phase'])for r in rows];ca='#637c9d';cb='#cc754e'
for a,c in [('A',ca),('B',cb)]:axs[0].plot(x,[r[a]['max_abs_roll_gradient_deg_per_forearm']for r in rows],'-o',color=c,label=a);axs[1].plot(x,[r[a]['edge_abs_strain_pct']['p95']for r in rows],'-o',color=c,label=a)
axs[0].set_title('Material roll gradient (proxy)');axs[0].set_ylabel('deg / normalized forearm');axs[1].set_title('Affected actual edge strain p95');axs[1].set_ylabel('% absolute edge length strain')
axs[2].bar(x-.18,[r['A']['whole_strict_proper_count']for r in rows],width=.36,color=ca,label='A original');axs[2].bar(x+.18,[r['B']['whole_strict_proper_count']for r in rows],width=.36,color=cb,label='B');axs[2].plot(x,[r['B']['novel_proper_ids_vs_A']for r in rows],'rx-',label='B novel IDs');axs[2].set_title('Full body strict proper crossings');axs[2].set_ylabel('actual triangle-pair count')
for ax in axs:ax.set_xticks(x,labels);ax.set_xlabel('Fixed held source phase');ax.grid(alpha=.2);ax.legend(fontsize=8)
fig.suptitle('Q9/e66: 38.91% roll gradient improvement, but 5/7 strict reject | 3 novel pair occurrences, 15 new small facets',fontsize=13,fontweight='bold');fig.tight_layout();fig.savefig(D/'actual-metric-chart.png');plt.close(fig)
print(json.dumps(result,indent=2))
