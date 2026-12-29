"""Reporting only. Actual original/candidate geometry and already scored thresholds unchanged."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw,ImageFont
from scout import *
from fit_export import NAME
D=Path(__file__).resolve().parent
d=json.loads((D/'evaluation.json').read_text());R=json.loads((D/'stock-native-receipt.json').read_text());q=json.loads((D/'source-qualification.json').read_text());Ac=json.loads((D/'private-held-controls.json').read_text());fit=json.loads((D/'private-fit-output.json').read_text())
maxlive=max(y['maxMm']for x in R['arms'].values()for r in x['readback']for y in r['owners'].values())
g6=R['three']=='179' and maxlive<=.05 and all(x['actualMeshes']==34 and len(x['readback'])==6 and x['nativeOwners']['Torso']['rawV']==26579 and x['nativeOwners']['Coat']['rawV']==36683 for x in R['arms'].values()) and len(R['arms']['T']['clipTracks'])==29 and all(len(R['arms'][a]['clipTracks'])==30 and R['arms'][a]['clipTracks'][NAME]==53 for a in 'AB')
gates={**d['gates_pre_live'],'G6_actual_stock_native_world_all_rows':bool(g6)};a,b=d['aggregate']['A'],d['aggregate']['B'];result={'status':'strict pass'if all(gates.values())else 'strict reject','strict_gate_count':sum(gates.values()),'strict_gate_total':len(gates),'gates':gates,'actual_source_scope':'true original Pilot authored Idle_Glove six measured partial pose states; oracle wrist/shoulder/clavicle and two scalar source segment rolls; one visible source material point B; not automatic detection, not continuous animation','actual_qualified_B_states':d['qualified_B_state_count'],'actual_marker_residual_max_px':max(x['B_marker_residual_px']for x in fit if x['qualified_marker']),'actual_held_aggregate':d['aggregate'],'actual_elbow_RMS_reduction_pct':100*(1-b['elbow_RMS_mm']/a['elbow_RMS_mm']),'actual_affected_RMS_reduction_pct':100*(1-b['affected_RMS_mm']/a['affected_RMS_mm']),'actual_stock_independent_world_max_mm':maxlive,'source_dev_visibility_elapsed_s':q['elapsed_s'],'actual_held_acquisition_elapsed_s':Ac['elapsed_s'],'actual_held_scoring_elapsed_s':d['elapsed_s']}
(D/'RESULT.json').write_text(json.dumps(result,indent=2)+'\n')
im=Image.open(D/'private-stock.png').convert('RGB');cell=320;rows=d['rows'];h=cell*2+38;out=Image.new('RGB',(3*cell+40,85+3*h),(243,242,239));draw=ImageDraw.Draw(out);reg='/usr/share/fonts/opentype/urw-base35/NimbusSans-Regular.otf';bold='/usr/share/fonts/opentype/urw-base35/NimbusSans-Bold.otf';F=lambda n,b=False:ImageFont.truetype(bold if b else reg,n)
draw.text((20,9),'Q9/e70 | Actual elbow inverse observation, six native states',font=F(25,1),fill='#1a2b3c');draw.text((20,40),'Original truth vs A static development pole vs B one visible actual 2D surface mark.',font=F(17),fill='#344559')
for j,k in enumerate(['T original author','A fixed trained pole','B + one 2D cue']):draw.text((24+j*cell,61),k,font=F(19,1),fill='#1a2b3c')
# Actual rear source control camera equals fixed stock rear camera; overlay measured native pixel centers, not symbolic guesses.
src=PosedGLB(SRC);assets={'T':src,'A':PosedGLB(D/'private-A.glb'),'B':PosedGLB(D/'private-B.glb')};cam=Camera((.22,1.17,.09),.85,180,15,size=(640,640))
for i,k in enumerate([0,2,4]):
 r=rows[k];y=85+i*h;draw.text((22,y+4),f"phase {r['phase']:.2f} | elbow error {r['arms']['A']['actual_elbow_world_error_mm']:.2f}→{r['arms']['B']['actual_elbow_world_error_mm']:.2f} mm | actual rear known mark outlined below",font=F(16),fill='#344559')
 for j,a0 in enumerate('TAB'):
   for mode in range(2):out.paste(im.crop((j*cell,(2*i+mode)*cell,(j+1)*cell,(2*i+mode+1)*cell)),(20+j*cell,y+30+mode*cell))
   x=assets[a0].parts(only=['Coat/0'],clip=CLIP if a0=='T'else NAME,time=r['time'])[0].points[30244];px=cam(x[None])[0,:2]*.5;x0,y0=20+j*cell+px[0],y+30+cell+px[1]
   draw.ellipse((x0-5,y0-5,x0+5,y0+5),outline='#ff3c48' if a0=='T'else '#e7a43d'if a0=='A'else '#4ce6c4',width=3)
out.save(D/'actual-stock-board.jpg',quality=93)
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,ax=plt.subplots(1,3,figsize=(13,4.3),dpi=145);x=np.arange(6);lab=[str(r['phase'])for r in rows]
for a0,c in [('A','#567399'),('B','#c36e42')]:
 ax[0].plot(x,[r['arms'][a0]['actual_elbow_world_error_mm']for r in rows],'-o',label=a0,color=c);ax[1].plot(x,[r['arms'][a0]['affected_world_error_mm']['RMS']for r in rows],'-o',label=a0,color=c);ax[2].plot(x,[sum(z['novel']for z in r['arms'][a0]['actual_source_relative_proper_by_owner'].values())for r in rows],'-o',label=a0,color=c)
for k,t,l in [(0,'True original elbow center error','mm'),(1,'True affected native surface RMS','mm'),(2,'Novel exact proper IDs vs source','pair occurrences')]:
 ax[k].set_title(t);ax[k].set_ylabel(l);ax[k].set_xticks(x,lab);ax[k].set_xlabel('Actual held source phase');ax[k].grid(alpha=.25);ax[k].legend()
fig.suptitle(f"Q9/e70 | B {result['strict_gate_count']}/{result['strict_gate_total']}: actual native elbow accuracy and exact contact acceptance separate",fontweight='bold');fig.tight_layout();fig.savefig(D/'actual-metric-chart.png');plt.close(fig)
print(json.dumps(result,indent=2))
