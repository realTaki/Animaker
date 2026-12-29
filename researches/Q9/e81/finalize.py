from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent
e=json.loads((D/'evaluation.json').read_text());s=json.loads((D/'stock-native-receipt.json').read_text());br=json.loads((D/'build-receipt.json').read_text());q=json.loads((D/'domain-qualification.json').read_text())
names={x['owner'].split('/')[0]:x['actual_raw_V']for x in q['actual_target_native_affected_owners']}
native={}
for a in ['T','A','B']:
 r=s['arms'][a];mx=max(v['maxMm']for x in r['readback']for v in x['owners'].values())
 cust=r['actualMeshes']==75 and len(r['readback'])==7 and len(r['clipTracks'])==(4 if a=='T'else 5) and set(r['nativeOwners'])==set(names) and all(x['owners'][n]['rows']==v for x in r['readback']for n,v in names.items())
 native[a]={'stock_three_revision':s['three'],'actual_native_rows':sum(v['rows']for x in r['readback']for v in x['owners'].values()),'actual_max_world_mm':mx,'stock_structural_support':cust,'pass':bool(cust and mx<=.05 and (a=='T'or r['clipTracks'].get('e81_normalized_wrist_reach')==11))}
arms={}
for a in 'AB':
 r=e['arms'][a];g={**r['gates_pre_stock'],'G6_actual_ordinary_native_stock_pose_readback':native[a]['pass']and native['T']['pass']}
 arms[a]={**{k:v for k,v in r.items()if k!='gates_pre_stock'},'gates':g,'pass_count':sum(g.values()),'scope_all_pass':all(g.values())}
cmp=e['comparative'];BvsA={k:sum(r['B_vs_A_actual_contacts'][k]for r in e['rows'])for k in ['comparison','candidate','novel','lost']}
result={'experiment':'Q9/e81','scope':e['scope'],'source_sha256':br['source_sha256'],'target_sha256':br['target_sha256'],'candidate_sha256':{a:br['arms'][a]['candidate_sha256']for a in 'AB'},'arms':arms,'comparative':cmp,'comparative_pass_count':sum(cmp.values()),'B_vs_A_actual_proper_pairs':BvsA,'native_stock':native,'source_qualification_min_circle_mm':q['actual_input_source_key_min_target_circle_radius_mm'],'source_qualification_max_reach_fraction':q['actual_input_source_key_max_source_reach_fraction'],'source_key_count':q['source_exact_key_count'],'source_qualification_actual_original_Step_context_dev_inherited':json.loads((D/'source-contact-qualification.json').read_text())['actual_full_source_context_total_proper'],'absolute_full_result':'B scoped pass'if arms['B']['scope_all_pass']and all(cmp.values())else 'strict reject','actual_build_s':br['elapsed_s'],'actual_cpu_evaluation_s':e['elapsed_s']}
(D/'RESULT.json').write_text(json.dumps(result,indent=2)+'\n')
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17);bold=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',21)
im=Image.open(D/'private-stock.png').convert('RGB');out=Image.new('RGB',(im.width+80,im.height+110),'white');d=ImageDraw.Draw(out);d.text((8,5),'Actual Manju native context and engineered Pilot wrist trajectory',font=bold,fill='black')
for i,txt in enumerate(['Original Step (different arm motion)','A: source segment direction','B: exact normalized wrist reach']):d.text((80+i*350+4,46),txt,font=font,fill='black')
out.paste(im,(80,82))
for j,r in enumerate([e['rows'][k]for k in [0,3,6]]):
 for m in range(2):d.text((6,82+(2*j+m)*350+8),f'{r["source_input_phase"]:.3f}\n'+('front'if m==0 else'oblique'),font=font,fill='black')
out.save(D/'actual-stock-board.jpg',quality=91)
# Actual metrics, no artificial source model.
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
fig,axs=plt.subplots(1,2,figsize=(12,4.2))
xx=np.arange(7);labels=[f'{r["source_input_phase"]:.3f}'for r in e['rows']]
for a,color in [('A','#b25c32'),('B','#336cc2')]:
    y=np.array([[r['arm'][a]['wrist'][k]['wrist_mm']for k in 'lr']for r in e['rows']])
    axs[0].plot(xx,y[:,0],'-o',c=color,label=f'{a} L');axs[0].plot(xx,y[:,1],'--o',c=color,alpha=.7,label=f'{a} R')
axs[0].axhline(2,c='grey',ls=':',label='held maximum 2 mm');axs[0].set_title('Actual native wrist vs engineered task, mm');axs[0].set_ylabel('absolute world error (mm)');axs[0].legend(fontsize=8)
axs[1].plot(xx,[r['actual_target_original_context_contact']for r in e['rows']],':o',label='original Step (different arm pose)',c='grey')
for a,c in [('A','#b25c32'),('B','#336cc2')]:axs[1].plot(xx,[r['arm'][a]['actual_pair_count']for r in e['rows']],'-o',c=c,label=f'{a} exact proper')
axs[1].plot(xx,[r['B_vs_A_actual_contacts']['novel']for r in e['rows']],'--s',c='black',label='B novel exact vs A');axs[1].set_title('Physical pair identities, full contextual test');axs[1].legend(fontsize=8)
for ax in axs:ax.set_xticks(xx,labels,rotation=30);ax.set_xlabel('actual source phase');ax.grid(alpha=.2)
fig.suptitle('Q9/e81: task-space reach and strict mesh context are separate');fig.tight_layout();fig.savefig(D/'actual-held-wrist-chart.png',dpi=144);plt.close(fig)
print(json.dumps(result,indent=2))
