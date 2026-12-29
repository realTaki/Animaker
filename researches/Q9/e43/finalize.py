"""Reporting only: exact saved native evaluation and actual renderer panel presentation."""
from pathlib import Path
import json,hashlib,collections
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
D=Path(__file__).resolve().parent;load=lambda x:json.loads((D/x).read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
e=load('evaluation.json');stock=load('stock-native-receipt.json');r=load('build-receipt.json');src=load('source-pose-qualification.json')
receipt={'scope':'actual native known rig, same original mesh, automatic seed weight field only','protocol_sha256':sha(D/'protocol-prefreeze.sha256'),'candidate_sha256':{a:r[a]['native_SHA256']for a in 'AB'},'original_source_SHA256':load('source-qualification.json')['source_sha256'],'actual_weight_L1':{a:e['original_weights_evaluator_only'][a]['L1_mean_all_physical_rows']for a in 'AB'},'arms':{},'comparison':e['comparison'],'timing_s':{'source_baseline':src['elapsed_s'],'A_B_build':[r[a]['fit_s']for a in 'AB'],'actual_held_CPU_contact':e['elapsed_s']},'original_inherited':[{k:v for k,v in a.items()}for a in src['states']]}
max_stock={a:max(x['maxMm']for x in v['readback'])for a,v in stock['arms'].items()}
assert len(stock['arms'])==3 and all(len(v['readback'])==13 and sum(x['rows']for x in v['readback'])==62088 for v in stock['arms'].values())
for a in 'AB':
 g={**e['arms'][a]['gates_pre_native'],'G5_actual_stock_all13_live':max_stock[a]<=.05 and max_stock['T']<=.05}
 counts=collections.Counter()
 for x in e['rows']:counts.update(x['arms'][a]['novel_pair_counts_vs_source'])
 receipt['arms'][a]={**e['arms'][a],'gates':g,'passed':sum(g.values()),'total':len(g),'novel_pair_occurrences_by_owner':dict(counts),'all_stock_live_read_rows':sum(x['rows']for x in stock['arms'][a]['readback']),'actual_max_own_stock_CPU_mm':max_stock[a],'max_state_normal_difference_p95_deg':max(x['arms'][a]['face_normal_difference_p95_deg']for x in e['rows']),'max_state_edge_relative_length_diff_p95':max(x['arms'][a]['edge_relative_length_difference_p95']for x in e['rows'])}
receipt['comparison_passed']=sum(receipt['comparison'].values());receipt['comparison_total']=len(receipt['comparison']);receipt['actual_gain_L1_percent']=100*(1-receipt['actual_weight_L1']['B']/receipt['actual_weight_L1']['A'])
receipt['actual_gain_RMS_mm']=receipt['arms']['A']['all_held_RMS_mm']-receipt['arms']['B']['all_held_RMS_mm'];receipt['actual_gain_RMS_percent']=100*receipt['actual_gain_RMS_mm']/receipt['arms']['A']['all_held_RMS_mm'];receipt['all12_actual_states_improve']=all(x['arms']['B']['RMS_mm']<x['arms']['A']['RMS_mm']for x in e['rows'][1:])
receipt['stock_original_max_CPU_mm']=max_stock['T'];receipt['verdict']='strict reject — both4/5 absolute, B2/3 comparative; genuine limited surface-metric improvement, not adoption'
# The projection below is reporting, not fit and not a repeat renderer.
s=np.load(D/'private-source-geometry.npz');q=np.load(D/'private-source-owner-seeds.npz');source=np.load(D/'private-native-stock-read.npz')
fi=s['source_faceIDs'];I=s['I'];ridx=s['source_rawIDs'];r2p=s['raw_to_phys'];first=np.zeros(len(s['P']),int);first[r2p]=np.arange(len(ridx));jmap={int(n):i for i,n in enumerate(fi)};fclass=q['geometry_group'][np.argmin(q['axis_owner_distance'][I].mean(1),1)];labels=['index','middle','ring','pinky','thumb','palm','forearm']
sp=load('private-source-pose-contact-identities.json');pp=load('private-actual-source-relative-pairs.json');novel=[];nids={}
for k,a,rows in pp:
 p=set(map(tuple,rows['hand_self']))-set(map(tuple,sp[k]['hand_self']));nids[k,a]=sorted(p)
 if not p:continue
 c=collections.Counter('|'.join(sorted((labels[fclass[jmap[f]]],labels[fclass[jmap[g]]])))for f,g in p)
 novel.append({'state':e['rows'][k]['name'],'arm':a,'actual_new_proper_self_pairs':len(p),'geometry_nearest_owner_label_diagnostic':dict(c)})
receipt['actual_new_self_pair_anatomical_classification']=novel
(D/'RESULT.json').write_text(json.dumps(receipt,indent=2)+'\n')
# selected actual ordinary+clay screenshot atlas, only labels/cell arrangement changed
im=Image.open(D/'private-stock.png').convert('RGB');assert im.size==(1536,1536)
canvas=Image.new('RGB',(1568,1830),'#edf1f4');d=ImageDraw.Draw(canvas);font=lambda n:ImageFont.load_default(size=n)
d.text((12,12),'Q9/e43 | Native Pilot right glove: weight binding only',font=font(25),fill='#1e3143')
d.text((12,47),'Actual stock source T / Euclidean A / surface-geodesic B. Both retain geometry; both fail new contact gate.',font=font(18),fill='#283c51')
for i,lab in enumerate(['T source color','A color','B color','T source clay','A clay','B clay']):d.text((12+i*258,83),lab,font=font(17),fill='#283c51')
for ri in range(6):
 y=128+ri*280
 d.text((12,y-19),stock['boardFrames'][ri//2]+' - native '+('view 1'if ri%2==0 else'view 2'),font=font(15),fill='#283c51')
 for ci in range(6):canvas.paste(im.crop((ci*256,ri*256,(ci+1)*256,(ri+1)*256)),(10+ci*258,y))
canvas.save(D/'actual-stock-board.jpg',quality=94,subsampling=0)
# Actual original same view CPU geometry diagnostic with projected face-center pairs;
# no fake visibility or intersection point reconstruction.
k=1;cam=load('stock-camera.json')[k];up=np.array(cam['up']);n=np.array(cam['directions'][0]);right=np.cross(up,n);right/=np.linalg.norm(right);center=np.array(cam['center']);fig,axs=plt.subplots(1,3,figsize=(11,4.5),constrained_layout=True)
for a,ax in zip('TAB',axs):
 X=source[a][k,:len(ridx)][first].astype(float);p=(X-center)@np.c_[right,up];z=(X-center)@n;order=np.argsort(z[I].mean(1));tri=p[I]*1000;norm=np.cross(X[I[:,1]]-X[I[:,0]],X[I[:,2]]-X[I[:,0]]);dot=abs(norm@n)/np.maximum(np.linalg.norm(norm,axis=1),1e-30);colors=plt.cm.Greys(.23+.55*dot)
 ax.add_collection(PolyCollection(tri[order],facecolors=colors[order],edgecolors='none'))
 ns=nids.get((k,a),[]);dots=[]
 for f,g in ns:
  u=tri[jmap[f]].mean(0);v=tri[jmap[g]].mean(0);ax.plot([u[0],v[0]],[u[1],v[1]],c='#d22238',alpha=.5,lw=.6);dots.extend([u,v])
 if dots:ax.scatter(*np.asarray(dots).T,s=9,c='#e21e36',alpha=.7)
 ax.set(xlim=(-100,100),ylim=(-125,125),aspect='equal',title=f'{a}: {len(ns) if a!="T" else 0} novel self pairs',xlabel='mm');ax.grid(alpha=.15)
axs[0].set_ylabel('mm');fig.suptitle('Actual Idle_Glove @ .17: source-relative proper contact diagnostic\nRed = projected centers of the two actual crossed faces (not confirmed visible intersections or contact points)',fontsize=11)
fig.savefig(D/'actual-contact-witness.jpg',dpi=150,bbox_inches='tight');plt.close(fig)
print(json.dumps(receipt,indent=2))
