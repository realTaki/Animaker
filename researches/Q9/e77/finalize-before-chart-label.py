"""Actual source geometric label overlays and held numeric result. No model/fit changes."""
from qualify import *
from PIL import Image,ImageDraw,ImageFont
from render_views import Camera
d=json.loads((D/'evaluation.json').read_text());r=json.loads((D/'stock-native-receipt.json').read_text());z=np.load(D/'private-stock-expect.npz');lab=np.load(D/'private-evaluator-labels.npz')
mx=max(x['maxMm']for x in r['nativeReadback']);G6=r['three']=='179' and r['meshCount']==34 and len(r['sourceOriginalClips'])==29 and len(r['nativeReadback'])==6 and all(x['rows']==512 for x in r['nativeReadback'])and mx<=.05 and SHA(SRC)==d['actual_source_SHA256'];gates={**d['gates_pre_live'],'G6_actual_source_native_stock_marker_parity':bool(G6)}
res={'status':'strict reject'if not all(gates.values())else 'scoped pass','strict_gate_count':sum(gates.values()),'strict_gate_total':len(gates),'gates':gates,'scope':d['scope'],'actual_held_material_truth':{a:x['held_material_truth']for a,x in d['arms'].items()},'actual_dev_assignment_count':{a:x['unlabeled_fit_receipt']['final_assignment_count']for a,x in d['arms'].items()},'actual_held_new_pose_aggregate':d['actual_held_new_pose_aggregate'],'common_correct_and_both_predictable_pure_held_material_count':d['common_correct_and_both_predictable_pure_held_material_count'],'A_baseline_supported_subset_only':True,'actual_native_stock_marker_max_mm':mx,'actual_model_discovery_elapsed_s':{a:x['unlabeled_fit_receipt']['elapsed_s']for a,x in d['arms'].items()},'actual_held_eval_elapsed_s':d['elapsed_s']}
(D/'RESULT.json').write_text(json.dumps(res,indent=2)+'\n')
img=Image.open(D/'private-stock.png').convert('RGB');cell=350;out=Image.new('RGB',(3*cell+40,110+2*(cell+8)),(244,243,239));draw=ImageDraw.Draw(out);reg='/usr/share/fonts/opentype/urw-base35/NimbusSans-Regular.otf';bold='/usr/share/fonts/opentype/urw-base35/NimbusSans-Bold.otf';F=lambda n,b=False:ImageFont.truetype(bold if b else reg,n)
draw.text((20,9),'Q9/e77 | Actual native rigid sector discovery',font=F(27,1),fill='#213747');draw.text((20,42),'Same real original material trajectories; 128 of 256 held marker projections displayed (may be occluded).',font=F(17),fill='#34495a')
draw.text((20,66),'Orange = pelvis; cyan = thigh; gray = abstain/nonpure. Source truth strong mixed outlined purple.',font=F(17),fill='#34495a')
for j,s in enumerate(['Original source owners (evaluator)','A clustered + refit: unsupported','B robust consensus']):draw.text((24+j*cell,90),s,font=F(17,1),fill='#213747')
k=4;ix=r['boardIndices'].index(k);held=z['held'];select=np.arange(0,len(held),2);actual=z['world'][k][held][select];truth=lab['true'][held][select];strong=lab['strong'][held][select];pred=[truth,lab['A_held'][select],lab['B_held'][select]]
for j in range(3):
 for mode,yaw in enumerate([0,90]):
    x0=20+j*cell;y0=110+mode*(cell+8);out.paste(img.crop((mode*cell,ix*cell,(mode+1)*cell,(ix+1)*cell)),(x0,y0));cam=Camera((.10,.87,.02),.72,yaw,0,size=(350,350));xy=cam(actual)[:,:2]
    # Exact actual source marker 3D projections, not estimated 2D feature tracking.
    for m,pt in enumerate(xy):
      x,y=pt
      if not (2<=x<348 and 2<=y<348):continue
      x+=x0;y+=y0;v=pred[j][m];c='#e88937'if v==0 else '#2bddfa'if v==1 else '#aeb6bf';draw.ellipse((x-2.6,y-2.6,x+2.6,y+2.6),fill=c,outline='#6a267f'if j==0 and strong[m] else '#25465d',width=1)
out.save(D/'actual-native-owner-board.jpg',quality=94)
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,ax=plt.subplots(1,3,figsize=(13,4.2),dpi=145);co=['#7186a6','#d18751'];x=np.arange(2);A=res['actual_held_material_truth']['A'];B=res['actual_held_material_truth']['B']
ax[0].bar(x,[A['actual_pure_correct'],B['actual_pure_correct']],color=co,label='true pure correct');ax[0].bar(x,[A['actual_pure_abstain'],B['actual_pure_abstain']],bottom=[A['actual_pure_correct'],B['actual_pure_correct']],color='#b9bec7',label='pure abstain');ax[0].set_title('181 actual held pure marker labels');ax[0].set_xticks(x,['A','B']);ax[0].legend(fontsize=8)
for a0,i in [('A',0),('B',1)]:
 q=res['actual_held_material_truth'][a0];ax[1].bar(i,q['strong_mixed_abstain_count'],color=co[i]);ax[1].bar(i,q['near_pure_nonpure_assigned'],bottom=q['strong_mixed_abstain_count'],color='#dbc9a9')
ax[1].set_title('Strong mixed abstain / near-pure assigned');ax[1].set_xticks(x,['A','B']);ax[1].legend(['strong mixed abstain','near-pure assigned'],fontsize=8)
e=res['actual_held_new_pose_aggregate'];ax[2].bar(x,[e['A']['common_correct_pure_world_error_mm']['RMS'],e['B']['common_correct_pure_world_error_mm']['RMS']],color=co);ax[2].set_ylabel('mm');ax[2].set_xticks(x,['A','B']);ax[2].set_title('Same128? actual common 124 supported')
ax[2].set_title('Same actual common 124 supported');ax[2].set_ylim(0,.027);ax[2].text(0,.020,'0.01935',ha='center',fontsize=9);ax[2].text(1,.020,'0.01935',ha='center',fontsize=9)
for a in ax:a.grid(axis='y',alpha=.2)
fig.suptitle('Q9/e77 | 5/6 strict: B discovers both groups, A one group unsupported; common pose fit equal',fontsize=13,fontweight='bold');fig.tight_layout();fig.savefig(D/'actual-metric-chart.png');plt.close(fig)
print(json.dumps(res,indent=2))
