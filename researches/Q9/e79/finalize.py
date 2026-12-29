"""Reporting-only actual native source comparison, no fit/weights/source changes."""
from qualify import *
from PIL import Image,ImageDraw,ImageFont
import json
D=Path(__file__).resolve().parent
d=json.loads((D/'evaluation.json').read_text());R=json.loads((D/'stock-native-receipt.json').read_text());q=json.loads((D/'source-qualification.json').read_text());f=json.loads((D/'fit-receipt.json').read_text());ids=json.loads((D/'private-held-pair-identities.json').read_text())
mx=max(y['maxMm']for x in R['arms'].values()for r in x['readback']for y in r['owners'].values());g7=R['three']=='179' and mx<=.05 and all(x['actualMeshes']==34 and x['nativeOwners']['Torso']['rawV']==26579 and len(x['clipTracks'])==29 and len(x['readback'])==5 for x in R['arms'].values())and SHA(SRC)==q['source_sha256'];gates={**d['gates_pre_live'],'G7_actual_stock_native_world_parity':bool(g7)}
ab_same=[]
for r in ids:
 keys=set(r['pairs']['A'])|set(r['pairs']['B']);ab_same.append(sum(len(set(map(tuple,r['pairs']['A'].get(k,[])))^set(map(tuple,r['pairs']['B'].get(k,[]))))for k in keys)==0)
out={'status':'strict reject'if not all(gates.values())else 'scoped pass','strict_gate_count':sum(gates.values()),'strict_gate_total':len(gates),'gates':gates,'scope':d['scope'],'actual_A_preclip_negative_rows':f['actual_A_negative_preclip_rows'],'actual_B_active_support_rows':f['actual_B_active_support_histogram'],'actual_native_observed_fit':d['actual_native_observed_fit'],'actual_true_source_W_error':d['actual_true_source_W_error'],'actual_true_native_held':d['actual_held_aggregate'],'actual_A_B_same_exact_proper_pair_sets_per_held':ab_same,'actual_native_stock_max_mm':mx,'actual_source_only_qualification_elapsed_s':q['elapsed_s'],'actual_fit_elapsed_s':f['elapsed_s'],'actual_held_elapsed_s':d['elapsed_s']}
(D/'RESULT.json').write_text(json.dumps(out,indent=2)+'\n')
im=Image.open(D/'private-stock.png').convert('RGB');cell=320;h=cell*2+38;board=Image.new('RGB',(3*cell+40,85+3*h),(243,242,239));draw=ImageDraw.Draw(board);reg='/usr/share/fonts/opentype/urw-base35/NimbusSans-Regular.otf';bold='/usr/share/fonts/opentype/urw-base35/NimbusSans-Bold.otf';F=lambda n,b=False:ImageFont.truetype(bold if b else reg,n)
draw.text((20,9),'Q9/e79 | Actual native four-bone inverse blend weights',font=F(25,1),fill='#1e2f43');draw.text((20,40),'Same original body, actual clips, 500 selected shoulder points; differences are submillimetre.',font=F(17),fill='#344559')
for j,k in enumerate(['T original author','A clip + renormalize','B exact simplex']):draw.text((24+j*cell,61),k,font=F(19,1),fill='#1e2f43')
for i,k in enumerate([0,2,4]):
 r=d['actual_native_held'][k];y=85+i*h;A,B=[r['arms'][a]for a in 'AB'];draw.text((22,y+4),f"{r['clip']} {r['phase']:.2f} | actual physical source RMS {A['actual_source_physical_selected_RMS_mm']['RMS']:.5f}→{B['actual_source_physical_selected_RMS_mm']['RMS']:.5f} mm",font=F(16),fill='#344559')
 for j in range(3):
    for m in range(2):board.paste(im.crop((j*cell,(2*i+m)*cell,(j+1)*cell,(2*i+m+1)*cell)),(20+j*cell,y+30+m*cell))
board.save(D/'actual-stock-board.jpg',quality=94)
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,ax=plt.subplots(1,3,figsize=(13.1,4.2),dpi=145);c=['#607da4','#cd7e49'];a,b=[d['actual_native_observed_fit'][x]for x in 'AB'];ha,hb=[d['actual_held_aggregate'][x]for x in 'AB']
ax[0].bar([0,1],[f['actual_A_negative_preclip_rows'],500-f['actual_A_negative_preclip_rows']],color=[c[1],c[0]]);ax[0].set_xticks([0,1],['A <0 preclip','No boundary']);ax[0].set_title('Actual observed boundary challenge');ax[0].text(0,12,'4 / 500',ha='center')
for i,v in enumerate([a['challenge_observed_scalar_RMS_mm'],b['challenge_observed_scalar_RMS_mm']]):ax[1].bar(i,v,color=c[i]);ax[1].text(i,v+.0002,f'{v:.6f}',ha='center',fontsize=9)
ax[1].set_xticks([0,1],['A','B']);ax[1].set_ylabel('mm');ax[1].set_title('Same 4 challenged measured native fits');ax[1].set_ylim(0,.027)
for i,v in enumerate([ha['challenged_physical_source_error_mm']['RMS'],hb['challenged_physical_source_error_mm']['RMS']]):ax[2].bar(i,v,color=c[i]);ax[2].text(i,v+.0002,f'{v:.6f}',ha='center',fontsize=9)
ax[2].set_xticks([0,1],['A','B']);ax[2].set_title('True source held error, same 4 rows');ax[2].set_ylabel('mm');ax[2].set_ylim(0,.035)
for p in ax:p.grid(axis='y',alpha=.2)
fig.suptitle('Q9/e79 | 3/7 strict: boundary sparse, tiny gains, same 35 novel proper occurrences',fontweight='bold');fig.tight_layout();fig.savefig(D/'actual-metric-chart.png');plt.close(fig)
print(json.dumps(out,indent=2))
