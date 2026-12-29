"""Source-safe actual stock/silhouette boards and final summary; no fit or evaluation change."""
from pathlib import Path
import numpy as np,json,hashlib
from PIL import Image,ImageDraw,ImageFont
from matplotlib import get_data_path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parent
sha=lambda n:hashlib.sha256((D/n).read_bytes()).hexdigest()
ev=json.loads((D/'evaluation.json').read_text());cmp=json.loads((D/'phase-comparative.json').read_text());f=json.loads((D/'fit-receipt.json').read_text());stock=json.loads((D/'stock-native-receipt.json').read_text());diag=json.loads((D/'post-fold-contact-diagnosis.json').read_text())
assert set(stock['arms'])=={'source','A','B'}and all(len(q)==4 for q in stock['arms'].values())
im=Image.open(D/'private/stock.png').convert('RGB');assert im.size==(1536,1152)
out=Image.new('RGB',(1536,1275),'#f7f4ee');draw=ImageDraw.Draw(out);font=ImageFont.truetype(str(Path(get_data_path())/'fonts/ttf/DejaVuSans.ttf'),22);small=ImageFont.truetype(str(Path(get_data_path())/'fonts/ttf/DejaVuSans.ttf'),15)
draw.text((10,5),'Actual 1,259T Sick skirt | identical 205 observed points and 72-vector shape budget, only material phase chart differs',font=font,fill='#203043')
for i,s in enumerate(['rest yaw22.5°','rest yaw142.5°','left forward33° / yaw82.5°','mixed walk / yaw285° tilt−12°']):draw.text((i*384+12,36),s,font=small,fill='#203043')
for j,(y,caption) in enumerate(zip([57,451,845],('ACTUAL SOURCE','A — original harmonic phase','B — actual longitudinal rail phase'))):
 out.paste(im.crop((0,j*384,1536,(j+1)*384)),(0,y));draw.rounded_rectangle((6,y+4,300,y+30),6,fill='white');draw.text((13,y+8),caption,font=small,fill='#203043')
draw.text((12,1240),'B clearer actual fold alignment; strict rejected (10 new self-contact occurrences in two held poses). No geometry adoption.',font=small,fill='#a42442')
out.save(D/'actual-phase-stock-comparison.jpg',quality=93)
archive=np.load(D/'private/held-render-archive.npz');fig,axes=plt.subplots(3,3,figsize=(9.5,9.4),layout='constrained');choices=[('rest',0),('right_back24',1),('mixed_walk_fresh',7)]
for j,(pose,i)in enumerate(choices):
 mask=archive[f'{pose}_source_mask'][i];img=archive[f'{pose}_source'][i];axes[j,0].imshow(img,cmap='gray',vmin=0,vmax=255);axes[j,0].set_title(f'{pose} | actual source')
 r=next(x for x in ev['states']if x['pose']==pose)
 for ax,k in zip(axes[j,1:],('A','B')):
  q=archive[f'{pose}_{k}_mask'][i];p=archive[f'{pose}_{k}'][i];rgb=np.repeat(p[:,:,None],3,axis=2);rgb[mask&~q]=[220,40,70];rgb[q&~mask]=[30,115,221];ax.imshow(rgb);v=r[k]['views'][i];ax.set_title(f'{k} | IoU {v["iou"]*100:.2f}%')
 for ax in axes[j]:ax.axis('off')
fig.suptitle('Actual held source/owner silhouette: red lost, blue extra, gray same predicted visible skirt\nHigh envelope overlap is not a fold or physical acceptance guarantee',fontsize=12)
fig.savefig(D/'actual-phase-held-masks.png',dpi=145)
gates={k:{**ev['summary'][k]['gates']}for k in ('A','B')}
for k,q in gates.items():q['G8_native_and_stock_static']=q.pop('G8_native_numeric')and len(stock['arms'][k])==4
result={'scope':'Actual same native CC0 Sick source identity, additional phase-aware visible source markers, same 205 matched target IDs, same 72 shared vector coefficient budget and true fixed waist/hem/rim, same original topology/UV/full8 normalized authored weights and rig; only material phase chart differs. Four fresh actual diagnostic native peak poses and new holdout views; historical rest source exposed.','verdict':'Directional phase-aware geometry improvement, but strict A4/8, B5/8, comparative3/4 and actual physical B reject. No art/production promotion.','absolute':gates,'absolute_passed':{k:sum(q.values())for k,q in gates.items()},'fresh_comparative':cmp,'all_state_summary':ev['summary'],'fit':f,'actual_new_pairs':{'occurrences':diag['new_pair_occurrences'],'unique':diag['unique_pair_ids'],'all_in_traced_lower_region':diag['all_in_traced_lower_region'],'rest_source_y_range_mm':diag['source_rest_y_mm_range'],'native_ring_id_union':diag['native_ring_id_union']},'native_candidate_sha256':ev['candidate_sha256'],'stock_static_position_reader_exact':True,'stock_scope':'Actual full8 native evaluation; stock shader uses exact static posed GLB positions, not live native skin1 consumption.','visual_review':'All 12 actual stock panels inspected. Phase B restores original longitudinal crease direction distinctly relative to A, but wrinkles/relief and contact remain; true B strict hits confirmed on actual posed face pairs.','artifact_sha256':{n:sha(n)for n in ('phase-source-qualification.sha256','prefit.sha256','fit-freeze.sha256','candidate-freeze.sha256','evaluation.json','phase-comparative.json','post-fold-contact-diagnosis.json','stock-native-receipt.json','actual-phase-stock-comparison.jpg','actual-phase-held-masks.png','actual-new-self-witness.png','actual-phase-source-qualification.png')}}
(D/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
