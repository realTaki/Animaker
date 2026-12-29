"""Source-safe actual stock annotation, mask chart and sealed e27 scalar result; no model fit."""
from pathlib import Path
import numpy as np,json,hashlib
from PIL import Image,ImageDraw,ImageFont
from matplotlib import get_data_path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parent;sha=lambda n:hashlib.sha256((D/n).read_bytes()).hexdigest()
ev=json.loads((D/'evaluation.json').read_text());f=json.loads((D/'fit-receipt.json').read_text());st=json.loads((D/'stock-native-receipt.json').read_text());d=json.loads((D/'actual-contact-diagnosis.json').read_text());assert set(st['arms'])=={'source','A','B'}and all(len(v)==4 for v in st['arms'].values())
im=Image.open(D/'private/stock.png').convert('RGB');assert im.size==(1536,1152);out=Image.new('RGB',(1536,1275),'#f7f4ee');draw=ImageDraw.Draw(out);font=ImageFont.truetype(str(Path(get_data_path())/'fonts/ttf/DejaVuSans.ttf'),22);small=ImageFont.truetype(str(Path(get_data_path())/'fonts/ttf/DejaVuSans.ttf'),15)
draw.text((10,5),'Actual Sick tight stocking band | same known body-derived 897T, source-measured offset magnitude 1.000508 mm',font=font,fill='#203043')
for i,s in enumerate(['rest yaw15°','knee70° / yaw75°','knee95° / yaw105° tilt15°','thigh20°+knee60° / yaw285° tilt−15°']):draw.text((i*384+12,36),s,font=small,fill='#203043')
for j,(y,caption) in enumerate(zip([57,451,845],('ACTUAL SOURCE (diagnostic blue band)','A — equal-magnitude radial offset','B — equal-magnitude native normal offset'))):
 out.paste(im.crop((0,j*384,1536,(j+1)*384)),(0,y));draw.rounded_rectangle((6,y+4,325,y+30),6,fill='white');draw.text((13,y+8),caption,font=small,fill='#203043')
draw.text((12,1240),'Submillimetre differences are hard to see at this scale. B 7/8 strict reject; actual measured native geometry and contact witnesses separate.',font=small,fill='#a42442')
out.save(D/'actual-stock-comparison.jpg',quality=93)
ar=np.load(D/'private/held-render-archive.npz');fig,axes=plt.subplots(3,3,figsize=(9.5,9.4),layout='constrained')
for i,(pose,v) in enumerate((('rest',0),('knee70',1),('knee95',6))):
 r=next(x for x in ev['states']if x['pose']==pose);mask=ar[f'{pose}_source_mask'][v];im=ar[f'{pose}_source'][v];axes[i,0].imshow(im,cmap='gray',vmin=0,vmax=255);axes[i,0].set_title(f'Actual source {pose}')
 for ax,k in zip(axes[i,1:],('A','B')):
  m=ar[f'{pose}_{k}_mask'][v];p=ar[f'{pose}_{k}'][v];rgb=np.repeat(p[:,:,None],3,axis=2);rgb[mask&~m]=[220,40,70];rgb[m&~mask]=[30,115,221];ax.imshow(rgb);ax.set_title(f'{k} target owner IoU {r[k]["views"][v]["iou"]*100:.3f}%')
 for ax in axes[i]:ax.axis('off')
fig.suptitle('Actual held stocking-band masks with fixed original body and other garments\nRed lost, blue extra. Tiny envelope differences do not prove native attachment safety.',fontsize=12);fig.savefig(D/'actual-held-mask-comparison.png',dpi=145)
gates={k:{**ev['summary'][k]['gates']}for k in ('A','B')}
for k,q in gates.items():q['G8_native_stock_static']=q.pop('G8_native_numeric')and len(st['arms'][k])==4
result={'scope':'Actual native body-derived 466V/897T Sick tight stocking local band with independently known body geometry, source-isolated actual visible oracle 59 marker observations and one shared 1.000508mm magnitude, A radial/B authored native normal. Source true original garment P/weights and mapping outside fit. Actual unchanged source garments/skin, free separate 35-vertex cut interfaces. Whole actual upper opening outside band.','verdict':'A4/8, B7/8 strict reject, B comparative4/4. Directional native-normal body-offset recovery strong, separate seam and native motion contact still fail. No universal constant thickness, no body skin suppression, no whole garment or art promotion.','absolute_gates':gates,'absolute_passed':{k:sum(v.values())for k,v in gates.items()},'summary':ev['summary'],'comparative':ev['comparative'],'fit':f,'actual_native_B_contact_diagnosis':d['B'],'native_candidate_sha256':ev['native_sha256'],'stock_static_position_reader_exact':True,'stock_native_scope':'Actual full8 native CPU posed geometry, ordinary stock static full8 snapshots verified exact positions, not a live skin1 consumer claim; source/candidates all visually very similar at this scale. Diagnostic color band, not original texture.','artifact_sha256':{n:sha(n)for n in ('observation-prefreeze.sha256','prefit.sha256','fit-freeze.sha256','candidate-freeze.sha256','evaluation.json','actual-contact-diagnosis.json','stock-native-receipt.json','actual-source-visible-stockings.png','actual-stock-comparison.jpg','actual-native-seam-diagnosis.png','actual-held-mask-comparison.png')}}
(D/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
