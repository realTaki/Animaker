"""Reporting-only actual outcome, observed cell geometry and frozen source/candidate views."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent
d=json.loads((D/'evaluation.json').read_text());R=json.loads((D/'stock-native-receipt.json').read_text());q=json.loads((D/'source-interval-qualification.json').read_text());Ac=json.loads((D/'private-held-controls.json').read_text());S=json.loads((D/'candidate-search.json').read_text());P=json.loads((D/'candidate-independent-support.json').read_text())
mx=max(y['maxMm']for x in R['arms'].values()for r in x['readback']for y in r['owners'].values())
g7=R['three']=='179' and mx<=.05 and all(x['actualMeshes']==34 and len(x['readback'])==6 and x['nativeOwners']['Torso']['rawV']==26579 and x['nativeOwners']['Coat']['rawV']==36683 for x in R['arms'].values()) and len(R['arms']['T']['clipTracks'])==29 and all(len(R['arms'][a]['clipTracks'])==30 and R['arms'][a]['clipTracks']['e72_contact_6_states']==53 for a in 'AB')
gates={**d['gates_pre_live'],'G7_actual_stock_native_world_all_rows':bool(g7)};a,b=d['aggregate']['A'],d['aggregate']['B'];rows=d['rows']
counts={a:sum(r['arms'][a]['actual_native_total_candidate_proper']for r in rows)for a in 'AB'};summ=[]
for r,z,ob,p in zip(rows,S['rows'],Ac['rows'],P):
 if not z['qualified']:summ.append({'phase':z['phase'],'qualified':False});continue
 center=np.asarray(ob['observed_rounded_pixel_center_xy'])
 opts=[{'angle_offset_deg':float(np.degrees(x['angle_rad']-z['A_angle_rad'])),'actual_pixel_offset_from_cell_center_px':(np.asarray(x['actual_pixel_xy'])-center).tolist(),'candidate_only_proper':x['actual_candidate_only_total_proper'],'actual_pixel_center_residual_px':float(np.sqrt(x['actual_squared_pixel_center_residual']))}for x in z['options']]
 summ.append({'phase':z['phase'],'qualified':True,'interval_width_deg':float(np.degrees(p['interval_rad'][0][1]-p['interval_rad'][0][0])),'A_option_index':0,'B_option_index':z['B_option_index'],'actual_candidate_only_options':opts,'final_A_total':r['arms']['A']['actual_native_total_candidate_proper'],'final_B_total':r['arms']['B']['actual_native_total_candidate_proper'],'all_native_count_replay_exact':all(r['arms'][a]['candidate_count_exact_replay']for a in 'AB')})
(D/'candidate-proxy-summary.json').write_text(json.dumps({'rows':summ,'scope':'actual source-qualified same marker pixel, candidate-only options; no held author source target used in selection'},indent=2)+'\n')
res={'status':'strict pass'if all(gates.values())else 'strict reject','strict_gate_count':sum(gates.values()),'strict_gate_total':len(gates),'gates':gates,'scope':'same actual source native Pilot original Idle_Glove, six fresh active phases, same known source marker pixel and oracle wrist/roll/clavicle/shoulder, B candidate-only exact full-context strict count within observation cell not source target novel identities; no detector or continuous claim','actual_qualified_states':d['qualified_B_state_count'],'A_B_actual_candidate_only_native_total_proper':counts,'candidate_only_total_reduction':counts['A']-counts['B'],'candidate_only_total_reduction_pct':100*(1-counts['B']/counts['A'])if counts['A']else None,'actual_held_independent_source_relative':d['aggregate'],'actual_total_candidate_options':sum(len(x['options'])for x in S['rows']),'native_stock_max_mm':mx,'source_interval_qualification_elapsed_s':q['elapsed_s'],'held_acquisition_elapsed_s':Ac['elapsed_s'],'candidate_only_search_elapsed_s':S['elapsed_s'],'held_independent_scoring_elapsed_s':d['elapsed_s']}
(D/'RESULT.json').write_text(json.dumps(res,indent=2)+'\n')
im=Image.open(D/'private-stock.png').convert('RGB');cell=320;h=cell*2+38;out=Image.new('RGB',(3*cell+40,85+3*h),(243,242,239));draw=ImageDraw.Draw(out);reg='/usr/share/fonts/opentype/urw-base35/NimbusSans-Regular.otf';bold='/usr/share/fonts/opentype/urw-base35/NimbusSans-Bold.otf';F=lambda n,b=False:ImageFont.truetype(bold if b else reg,n)
draw.text((20,9),'Q9/e72 | Native physical refinement within one actual pixel',font=F(25,1),fill='#1a2b3c');draw.text((20,40),'Same measurable cue, true source context. T original, A observation-only, B candidate-count selection.',font=F(16),fill='#344559')
for j,k in enumerate(['T original author','A observation only','B physical proxy']):draw.text((24+j*cell,61),k,font=F(19,1),fill='#1a2b3c')
for i,k in enumerate([0,2,4]):
 r=rows[k];y=85+i*h;aa,bb=[r['arms'][a]for a in 'AB'];draw.text((22,y+4),f"phase {r['phase']:.2f} | native proper count {aa['actual_native_total_candidate_proper']} → {bb['actual_native_total_candidate_proper']} | source elbow error {aa['actual_elbow_world_error_mm']:.3f}→{bb['actual_elbow_world_error_mm']:.3f} mm",font=F(15),fill='#344559')
 for j,a0 in enumerate('TAB'):
   for mode in range(2):out.paste(im.crop((j*cell,(2*i+mode)*cell,(j+1)*cell,(2*i+mode+1)*cell)),(20+j*cell,y+30+mode*cell))
out.save(D/'actual-stock-board.jpg',quality=93)
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,ax=plt.subplots(1,3,figsize=(13.5,4.3),dpi=145);x=np.arange(6);lab=[str(r['phase'])for r in rows];colors={'A':'#567399','B':'#c36e42'}
for a0,col in colors.items():
 ax[0].plot(x,[r['arms'][a0]['actual_native_total_candidate_proper']for r in rows],'-o',label=a0,color=col);ax[1].plot(x,[sum(z['novel']for z in r['arms'][a0]['actual_source_relative_proper_by_owner'].values())for r in rows],'-o',label=a0,color=col);ax[2].plot(x,[r['arms'][a0]['affected_world_error_mm']['RMS']for r in rows],'-o',label=a0,color=col)
for k,t,l in [(0,'Candidate-only exact proper count','pair occurrences'),(1,'Independent true source-relative novel pairs','pair occurrences'),(2,'True original affected native shape RMS','mm')]:
 ax[k].set_title(t);ax[k].set_ylabel(l);ax[k].set_xticks(x,lab);ax[k].set_xlabel('Actual fresh held phase');ax[k].grid(alpha=.25);ax[k].legend()
fig.suptitle(f"Q9/e72 | {res['strict_gate_count']}/{res['strict_gate_total']} strict: local candidate count is not source-relative identity",fontweight='bold');fig.tight_layout();fig.savefig(D/'actual-metric-chart.png');plt.close(fig)
# Show actual six tested observations inside exact pixel cell at largest candidate-only reduction (presentation-selected, not optimizer).
keep=[z for z in summ if z['qualified']];z=max(keep,key=lambda x:x['final_A_total']-x['final_B_total']);fig,ax=plt.subplots(figsize=(6.6,5.1),dpi=140);ax.add_patch(plt.Rectangle((-.5,-.5),1,1,fill=False,edgecolor='#3a506b',linewidth=2));O=z['actual_candidate_only_options'];pts=np.array([o['actual_pixel_offset_from_cell_center_px']for o in O]);ax.plot(pts[1:,0],pts[1:,1],'-o',color='#a5a9b0',label='five prespecified feasible samples')
for i,o in enumerate(O):
 x0,y0=pts[i];
 if i>0 and o['candidate_only_proper']==O[0]['candidate_only_proper'] and np.linalg.norm(pts[i]-pts[0])<.05:continue
 ax.annotate(str(o['candidate_only_proper']),(x0,y0),xytext=(5,6),textcoords='offset points',fontsize=8)
for k,co,l in [(0,'#395e91','A observation only'),(z['B_option_index'],'#d06f3c','B candidate-only min')]:ax.scatter(*pts[k],s=120,facecolors='none',edgecolors=co,linewidth=2,label=l,zorder=10)
ax.set_xlim(-.63,.70);ax.set_ylim(.6,-.6);ax.set_aspect('equal');ax.set_xlabel('Actual projected x relative to observed pixel center (px)');ax.set_ylabel('Actual projected y relative to observed pixel center (px)');ax.set_title(f"Actual pixel at phase {z['phase']:.2f}: candidate proper counts");ax.legend(fontsize=8,loc='best');ax.grid(alpha=.2);fig.tight_layout();fig.savefig(D/'actual-observed-pixel-search.png');plt.close(fig)
print(json.dumps(res,indent=2))
