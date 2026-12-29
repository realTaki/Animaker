from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw,ImageFont
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parent
e=json.loads((D/'evaluation.json').read_text());stock=json.loads((D/'stock-native-receipt.json').read_text());src=json.loads((D/'source-qualification.json').read_text());pred=json.loads((D/'private-estimated-lines.json').read_text())
g={**e['absolute_gates_before_stock'],'G5_actual_native_source_stock_readback':stock['three']=='179' and stock['meshCount']==34 and len(stock['sourceOriginalClips'])==29 and stock['rawOwnerVertices']==src['actual_raw_vertices'] and len(stock['nativeReadback'])==9 and all(r['rows']==160 and r['maxMm']<=.05 for r in stock['nativeReadback'])}
c=e['comparative_gates'];result={'scope':e['scope'],'experiment':'Q9/e85','absolute_gates':g,'absolute_pass_count':sum(g.values()),'comparative_gates':c,'comparative_pass_count':sum(c.values()),'strict_verdict':'pass'if all(g.values())and all(c.values())else'reject','actual_line_metrics':e['true_source_line_metrics'],'actual_held_aggregate':e['actual_held_aggregate'],'B_conditioning':e['B_conditioning'],'B_loo_diagnostic':e['B_loo_diagnostic'],'actual_native_source_stock_max_mm':max(x['maxMm']for x in stock['nativeReadback']),'actual_native_source_stock_raw_rows':sum(x['rows']for x in stock['nativeReadback']),'source_observation_cost':{'A_rest_real_positions':pred['A']['observed_rest_positions'],'B_rest_real_positions':pred['B']['observed_rest_positions'],'B_additional_actual_dev_positions':pred['B']['additional_dev_positions'],'same_actual_held_pose_marker_count':96,'same_independent_distal_probe_count':32,'held_poses':5},'source_sha256':src['source_sha256'],'fit_elapsed_s':pred['elapsed_s'],'evaluate_elapsed_s':e['elapsed_s']}
(D/'RESULT.json').write_text(json.dumps(result,indent=2)+'\n')
fontbase=Path(matplotlib.get_data_path())/'fonts/ttf'
font=ImageFont.truetype(str(fontbase/'DejaVuSans.ttf'),17);bold=ImageFont.truetype(str(fontbase/'DejaVuSans-Bold.ttf'),20);small=ImageFont.truetype(str(fontbase/'DejaVuSans.ttf'),14)
im=Image.open(D/'private-stock.png').convert('RGB');assert im.size==(700,1400)
out=Image.new('RGB',(870,1508),'white');d=ImageDraw.Draw(out);d.text((8,7),'Actual native Pilot leg: hinge line projection',font=bold,fill='black')
d.text((8,38),'Known native 3D material tracks; overlays may be occluded in this view',font=small,fill='black')
d.text((8,58),'Author true line (black), rest-only A (orange), dynamic B (blue)',font=small,fill='black')
d.text((170,80),'Front',font=font,fill='black');d.text((520,80),'Side',font=font,fill='black')
out.paste(im,(170,106));vis=json.loads((D/'private-line-visual.json').read_text())
data=[{'clip':'Native rest','phase':0,'true_native_pivot':vis['true_rest'],'true_native_axis':vis['true_axis'],'A_point':vis['A']['point'],'A_axis':vis['A']['axis'],'B_point':vis['B']['point'],'B_axis':vis['B']['axis']},*[vis['held'][i]for i in [0,2,4]]]
def project(p,mode,row):
    h=(p[0]-.10)if mode==0 else-(p[2]-.02)
    return (170+mode*350+350*(.5+h/1.12),106+row*350+350*(.5-(p[1]-.53)/1.12))
for row,r in enumerate(data):
    d.text((8,106+row*350+10),f'{r["clip"]}\nphase {r["phase"]:.2f}',font=small,fill='black')
    for mode in range(2):
        for p0,n0,color,w in [('true_native_pivot','true_native_axis','#222',4),('A_point','A_axis','#e28225',3),('B_point','B_axis','#1889cb',2)]:
            p=np.array(r[p0]);n=np.array(r[n0]);xy=[project(p-.105*n,mode,row),project(p+.105*n,mode,row)]
            d.line(xy,fill=color,width=w)
out.save(D/'actual-native-hinge-board.jpg',quality=92)
fig,ax=plt.subplots(1,3,figsize=(13.2,4.1))
a,b=e['true_source_line_metrics']['A'],e['true_source_line_metrics']['B']
for i,(key,label)in enumerate([('true_authored_rest_axis_error_deg','Author line direction error (°)'),('true_authored_rest_pivot_perpendicular_line_distance_mm','Author pivot → estimated line (mm)')]):
  val=[a[key],b[key]];ax[i].bar(['A rest','B observed motion'],val,color=['#dd832c','#178acb']);ax[i].set_title(label)
  for j,v in enumerate(val):ax[i].text(j,v,f'{v:.3f}',ha='center',va='bottom',fontsize=10)
x=np.arange(5);labels=[r['clip'].split('_')[0]+'\n'+f'{r["phase"]:.2f}'for r in e['actual_held']]
for k,color in [('A','#dd832c'),('B','#178acb')]:ax[2].plot(x,[r['arm'][k]['actual_independent_32_distal_probe_error_mm']['RMS']for r in e['actual_held']],'-o',label=k,c=color)
ax[2].set_xticks(x,labels);ax[2].legend();ax[2].set_title('Observed held probe world RMS (mm)');ax[2].grid(alpha=.25)
fig.suptitle('Q9/e85 actual native geometry: source motion identifies line, not axial joint origin')
fig.tight_layout();fig.savefig(D/'actual-native-hinge-chart.png',dpi=144);plt.close(fig)
print(json.dumps(result,indent=2))
