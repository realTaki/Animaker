from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw,ImageFont
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parent
e=json.loads((D/'evaluation.json').read_text());b=json.loads((D/'build-receipt.json').read_text());q=json.loads((D/'source-qualification.json').read_text());src=json.loads((D/'source-body-scope.json').read_text());s=json.loads((D/'stock-native-receipt.json').read_text())
stock=[]
for A in 'AB':
 v=s['arms'][A];pass0=v['meshCount']==34 and len(v['sourceNativeClips'])==(29 if A=='A'else 30) and len(v['readback'])==9
 rows=0;mm=0;direct=0;clock=0
 for ev,row in zip(e['held_rows'],v['readback']):
  act=row['action'];phase=ev['actual_lower_time'];tm=ev['time']
  if A=='A':pass0=pass0 and act['lowerTracks']==10 and act['upperTracks']==43;clock=max(clock,abs(act['lowerTime']-phase),abs(act['upperTime']-tm))
  else:pass0=pass0 and act['portableTracks']==53;clock=max(clock,abs(act['portableTime']-tm))
  for n,z in row['body'].items():
   rows+=z['rows'];mm=max(mm,z['maxMm']);direct=max(direct,z['nativeDirectAmaxMm']or 0);pass0=pass0 and z['rows']==(60837 if n=='Legs'else 64)
 stock.append({'arm':A,'actual_stock_ordinary_body_rows':rows,'CPU_vs_stock_world_max_mm':mm,'actual_stock_direct_A_max_mm':direct if A=='B'else None,'actual_stock_native_action_clock_max_s':clock,'structural':bool(pass0),'pass':bool(pass0 and mm<=.05 and direct<=.05 and clock<=1e-6)})
g={**e['gates_pre_stock'],'G5_actual_ordinary_native_stock_runtime_and_portable_parity':s['three']=='179'and all(v['pass']for v in stock)}
r={'experiment':'Q9/e88','scope':e['scope'],'gates':g,'pass_count':sum(g.values()),'strict_verdict':'pass'if all(g.values())else'reject','actual_max_ordinary_body_world_mm':e['actual_max_world_ordinary_body_mm'],'actual_max_ordinary_body_RMS_mm':e['actual_max_ordinary_body_RMS_mm'],'actual_ordinary_body_proper_A':e['physical_A_occurrences'],'actual_ordinary_body_proper_B':e['physical_B_occurrences'],'actual_ordinary_body_novel_B':e['physical_novel'],'actual_ordinary_body_lost_B':e['physical_lost'],'literal_identical_ordinary_body_world_and_original_indices_reuse_states':e['literal_identical_world_and_indices_reuse_states'],'source_body_dev_original_inherited_proper':src['actual_body_only_source_dev_total'],'actual_stock':stock,'source_sha256':b['source_sha256'],'candidate_sha256':b['candidate_sha256'],'source_two_complete_lower_cycles_and_partial_s':q['final_source_lower_partial_s'],'source_original_lower_keys':q['actual_lower_common_key_count'],'native_portable_lower_keys':b['lower_native_shared_input_count'],'source_bytes':b['original_source_bytes'],'portable_bytes':b['portable_source_bytes'],'native_file_extra_bytes':b['portable_source_bytes']-b['original_source_bytes'],'build_elapsed_s':b['elapsed_s'],'evaluate_elapsed_s':e['elapsed_s']}
(D/'RESULT.json').write_text(json.dumps(r,indent=2)+'\n')
fontbase=Path(matplotlib.get_data_path())/'fonts/ttf';font=ImageFont.truetype(str(fontbase/'DejaVuSans.ttf'),16);bold=ImageFont.truetype(str(fontbase/'DejaVuSans-Bold.ttf'),21)
im=Image.open(D/'private-stock.png').convert('RGB');assert im.size==(1140,1425)
out=Image.new('RGB',(1290,1520),'white');d=ImageDraw.Draw(out);d.text((7,8),'Actual source native runtime layering vs single standard portable clip',fill='black',font=bold)
d.text((150,43),'A original native source 10 lower +43 upper masks',fill='black',font=font);d.text((720,43),'B one portable native 53-track clip',fill='black',font=font)
for i,lab in enumerate(['front','side','front','side']):d.text((150+i*285+6,67),lab,font=font,fill='black')
out.paste(im,(150,94))
for j,i in enumerate([1,2,4,5,8]):row=e['held_rows'][i];d.text((7,94+285*j+8),row['label'].replace('_',' ')+'\n'+f'{row["time"]:.6f}s',font=font,fill='black')
out.save(D/'actual-stock-layer-board.jpg',quality=92)
fig,ax=plt.subplots(1,2,figsize=(13,4.4));x=np.arange(len(e['held_rows']));labels=[t['label'].replace('_','\n')for t in e['held_rows']]
ax[0].plot(x,[t['actual_ordinary_body_all_raw_world_mm']['max']for t in e['held_rows']],'-o',label='actual all body raw max');ax[0].plot(x,[t['actual_ordinary_body_all_raw_world_mm']['RMS']for t in e['held_rows']],'-o',label='actual all body raw RMS');ax[0].axhline(.01,ls=':',c='grey',label='max gate .01mm');ax[0].legend(fontsize=8);ax[0].set_title('Native body world pose difference (mm)')
ax[1].plot(x,[sum(v['A']for v in t['actual_ordinary_body_exact_proper'].values())for t in e['held_rows']],'-o',c='#cf7430',label='A proper inherited');ax[1].plot(x,[sum(v['B']for v in t['actual_ordinary_body_exact_proper'].values())for t in e['held_rows']],'--s',c='#2887c1',label='B proper');ax[1].plot(x,[sum(v['novel']+v['lost']for v in t['actual_ordinary_body_exact_proper'].values())for t in e['held_rows']],'-^',c='black',label='actual changed pair IDs');ax[1].legend(fontsize=8);ax[1].set_title('Actual ordinary body/clothing strict proper pair IDs')
for a in ax:a.set_xticks(x,labels,rotation=30,fontsize=8);a.grid(alpha=.25)
fig.suptitle('Q9/e88: disjoint actual author native input, engineered runtime composite only');fig.tight_layout();fig.savefig(D/'actual-held-layer-chart.png',dpi=144);plt.close(fig)
print(json.dumps(r,indent=2))
