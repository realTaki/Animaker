"""Actual source marker and pivot reporting only; no fit or source asset edit."""
from qualify import *
from render_views import Camera
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent
e=json.loads((D/'evaluation.json').read_text());r=json.loads((D/'stock-native-receipt.json').read_text());v=json.loads((D/'private-truth-visual.json').read_text());z=np.load(D/'private-stock-expect.npz');q=json.loads((D/'source-qualification.json').read_text())
mx=max(x['maxMm']for x in r['nativeReadback']);gate=r['three']=='179'and r['meshCount']==34 and len(r['sourceOriginalClips'])==29 and len(r['nativeReadback'])==8 and all(x['rows']==18 for x in r['nativeReadback']) and mx<=.05 and SHA(SRC)==q['source_sha256'];gates={**e['gates_pre_live'],'G7_native_original_source_stock_observations':bool(gate)}
a,b=[e['rest'][k]['actual_rest_true_pivot_error_mm']for k in 'AB'];result={'status':'strict reject'if not all(gates.values())else 'scoped pass','strict_gate_count':sum(gates.values()),'strict_gate_total':len(gates),'gates':gates,'scope':e['scope'],'true_source_rest_errors_mm':e['rest'],'actual_A_ambiguity_line_true_source_distance_mm':e['actual_A_line_true_source_pivot_distance_mm'],'actual_shared_source_prior_error_mm':e['actual_shared_prior_true_pivot_error_mm'],'actual_B_point_gain_mm':a-b,'actual_B_point_relative_gain_pct':100*(1-b/a),'actual_rank_condition':e['actual_estimated_conditioning'],'actual_true_held_aggregate':e['held_aggregate'],'actual_native_stock_max_mm':mx,'actual_source_only_qualification_s':q['elapsed_s'],'actual_held_eval_s':e['elapsed_s']}
(D/'RESULT.json').write_text(json.dumps(result,indent=2)+'\n')
im=Image.open(D/'private-stock.png').convert('RGB');cell=350;hh=cell+37;out=Image.new('RGB',(740,110+5*hh),(243,242,240));d=ImageDraw.Draw(out);reg='/usr/share/fonts/opentype/urw-base35/NimbusSans-Regular.otf';bold='/usr/share/fonts/opentype/urw-base35/NimbusSans-Bold.otf';F=lambda n,b=False:ImageFont.truetype(bold if b else reg,n)
d.text((20,8),'Q9/e75 | Actual native hip pivot observations',font=F(26,1),fill='#233a4b');d.text((20,39),'Equal18 native 3D measurements: 9×2 in one pose vs 3×2×3 poses.',font=F(18),fill='#314a5d');d.text((20,62),'Projected known material IDs may be occluded; not 2D marker tracking.',font=F(17),fill='#314a5d')
for j,label in enumerate(['Actual front','Actual profile']):d.text((25+j*350,88),label,font=F(18,1),fill='#314a5d')
roster=json.loads((D/'stock-roster.json').read_text())
# Actual known native point projections and (held only) actual inferred source joint world probes.
for i,k in enumerate(r['boardIndices']):
 y=110+i*hh;t=roster[k];d.text((23,y+3),f"{t['clip']} @ {t['phase']:.2f} | "+('training, B 3/group'+(' + A 9/group' if k==2 else '')if k<3 else 'held actual source pivot probes'),font=F(17),fill='#263a4b')
 for j,yaw in enumerate([0,90]):
    out.paste(im.crop((j*cell,i*cell,(j+1)*cell,(i+1)*cell)),(20+j*cell,y+28));cam=Camera((.10,.87,.02),1.05,yaw,0,size=(350,350));xy=cam(z['world'][k])[:,:2]
    if k<3:
       for idx,(x0,y0)in enumerate(xy):
          core=idx%9<3;show=core or k==2
          if not show:continue
          x0+=20+j*cell;y0+=y+28;color='#ff9a3d'if idx<9 else '#20c6ed'
          d.ellipse((x0-3,y0-3,x0+3,y0+3),outline=color,fill=color if core else None,width=1)
    else:
       u=v['held'][k-3];xy2=cam(np.asarray([u['true'],u['A'],u['B']]))[:,:2]
       for ll,(x0,y0)in enumerate(xy2):
          x0+=20+j*cell;y0+=y+28;rad=[7,5,3][ll];co=['#ffffff','#ff9a3d','#23d6f0'][ll];d.ellipse((x0-rad,y0-rad,x0+rad,y0+rad),outline=co,width=2)
out.save(D/'actual-native-observation-board.jpg',quality=94)
# Real aggregate: rank conditioning, true rest point, five new source probes.
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,ax=plt.subplots(1,3,figsize=(13.1,4),dpi=145);colors=['#667c99','#c0724d'];A=e['actual_estimated_conditioning']['A'];B=e['actual_estimated_conditioning']['B'];x=np.arange(3)
ax[0].bar(x-.18,A['singular_values'],width=.36,color=colors[0],label='A one pose');ax[0].bar(x+.18,B['singular_values'],width=.36,color=colors[1],label='B three');ax[0].axhline(.1,ls='--',color='k',label='rank cutoff');ax[0].set_xticks(x,['σ1','σ2','σ3']);ax[0].set_title('True measured source pivot conditioning');ax[0].set_yscale('log');ax[0].set_ylim(1e-17,3);ax[0].legend(fontsize=8);ax[0].grid(alpha=.2)
ax[1].bar([0,1,2],[e['actual_A_line_true_source_pivot_distance_mm'],a,b],color=['#a2afc1',colors[0],colors[1]]);ax[1].set_xticks([0,1,2],['A line','A prior point','B unique']);ax[1].set_ylabel('True source rest error (mm)');ax[1].set_title('Line vs conditional and unique center')
for i,x in enumerate([e['actual_A_line_true_source_pivot_distance_mm'],a,b]):ax[1].text(i,x+.035,f'{x:.3f}',ha='center',fontsize=9)
for i,k in enumerate('AB'):ax[2].plot(np.arange(len(e['held'])),[x['arms'][k]['actual_source_world_joint_probe_center_error_mm']for x in e['held']],'-o',label=k,color=colors[i])
ax[2].set_xticks(range(5),['Walk','Run','Land','Stroll','Jump']);ax[2].set_ylabel('True author center error (mm)');ax[2].set_title('Five new actual native pose probes');ax[2].legend();ax[2].grid(alpha=.2)
fig.suptitle('Q9/e75 | 6/7 strict: genuine unique rank-3 pivot, conditional point gain below 3mm gate',fontweight='bold');fig.tight_layout();fig.savefig(D/'actual-metric-chart.png');plt.close(fig)
# Actual relative rest coordinates, projected into source A ambiguity axis and independent B transverse.
t=np.asarray(v['true_rest']);A0=np.asarray(v['A'])-t;B0=np.asarray(v['B'])-t;axis=np.asarray(v['Aaxis']);perp=B0-axis*(B0@axis);perp=perp/np.linalg.norm(perp)if np.linalg.norm(perp)>1e-12 else np.cross(axis,[0,0,1])/np.linalg.norm(np.cross(axis,[0,0,1]))
P=np.asarray([[0,0],[A0@axis,A0@perp],[B0@axis,B0@perp]])*1000
fig,ax=plt.subplots(figsize=(7.2,3.9),dpi=145);ax.axhline(P[1,1],ls='--',color=colors[0],label='A true measured rank-2 line (unbounded here)')
for k,l,c in [(0,'True author pivot','#2a9c60'),(1,'A conditional representative',colors[0]),(2,'B unique point',colors[1])]:
 ax.scatter(*P[k],c=c,s=95,label=l,zorder=10)
ax.set_xlabel('Along actual A null direction (mm relative to source true)');ax.set_ylabel('Transverse coordinate (mm)');ax.set_title('Actual source-relative coordinate diagnostic (zoomed)');ax.grid(alpha=.2);ax.legend(fontsize=8);fig.tight_layout();fig.savefig(D/'actual-pivot-ambiguity.png');plt.close(fig)
print(json.dumps(result,indent=2))
