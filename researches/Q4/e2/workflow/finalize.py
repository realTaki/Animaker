"""Final combined source/stock analysis figure and actual raster comparison."""
import argparse,json,hashlib
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np
from study import sha,save
p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--reference',type=Path,required=True);a=p.parse_args();D=a.run
ref=Image.open(a.reference).convert('RGB')
arms=['A','B','C'];imgs={k:Image.open(D/f'{k}-actual.png').convert('RGB') for k in arms};arr={k:np.asarray(v) for k,v in imgs.items()}
receipts={k:json.loads((D/f'{k}-actual.json').read_text()) for k in arms}
assert all(receipts[k]['camera']==receipts['A']['camera'] and receipts[k]['target']==receipts['A']['target'] for k in arms)
assert all(np.array_equal(arr[k][:220],arr['A'][:220]) for k in arms)
rows=[]
for i,s in enumerate(['open','half','closed','smile']):
 for j,y in enumerate([0,45,-45]):
  r={'state':s,'yaw':y}
  for k in arms:
   z=arr[k][(i+4)*220:(i+5)*220,j*400:(j+1)*400]
   r[k]={'visible_upper_lash_px':int(np.all(z==[255,0,0],axis=2).sum()),'visible_fixed_optic_px':int(np.all(z==[0,255,0],axis=2).sum()),'visible_lower_ink_px':int(np.all(z==[255,255,0],axis=2).sum())}
  rows.append(r)
optic=all(r['C']['visible_fixed_optic_px']<=r['A']['visible_fixed_optic_px']+2 for r in rows if r['state'] in ['closed','smile'])
C=json.loads((D/'C-result.json').read_text())
save(D/'final-visual.json',{'actual_capture_sha':{k:sha(D/f'{k}-actual.png') for k in arms},'actual_receipt_sha':{k:sha(D/f'{k}-actual.json') for k in arms},'all_neutral_rgb_exact':True,'camera_identical':True,'C_closed_smile_optic_gate':optic,'C_combined_numeric_gates':{**C['numeric_gates'],'visible_optic_nonregress':optic},'visual_gate_B':False,'visual_gate_C':False,'verdict':'Both unaccepted. C recovers substantial closed thickness, but source smile is a smooth upward curve while C shows uneven triangular spikes/undulating ink, not source-like. A shares upstream eye carrier and old face shading limitations.','rows':rows})
font='/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf'
if not Path(font).exists():font='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf'
F=lambda n:ImageFont.truetype(font,n)
cw,ch=224,123;left=250;W=left+9*cw;H=110+4*ch+95
b=Image.new('RGB',(W,H),'#f6f7f8');v=ImageDraw.Draw(b)
v.text((14,12),'Q4/e2  |  Original eyelash motion vs separate rooted fold vs source-shaped targets',font=F(30),fill='#182330')
v.text((14,52),'Real Pilot standard GLB animation · same open surface, eye optics, poses and cameras · original source sheet at left',font=F(21),fill='#42505c')
v.text((13,84),'Generated drawing',font=F(19),fill='#18303e')
for j,y in enumerate(['front','+45°','−45°']):
 for i,k in enumerate(arms):v.text((left+(j*3+i)*cw+8,83),k+' '+y,font=F(19),fill='#17212b')
for i,s in enumerate(['open','half','closed','smile']):
 y=110+i*ch;v.text((12,y+3),s.upper(),font=F(18),fill='#17212b')
 if s!='half':
  cell={'open':0,'closed':1,'smile':2}[s];z=ref.crop((140+cell*724,312,590+cell*724,428));z.thumbnail((left-20,ch-27));b.paste(z,(10,y+25))
 else:v.text((10,y+61),'No half-blink source',font=F(18),fill='#596673')
 for j in range(3):
  for k,arm in enumerate(arms):
   z=imgs[arm].crop((j*400,i*220,(j+1)*400,(i+1)*220)).resize((cw,ch),Image.Resampling.LANCZOS);b.paste(z,(left+(j*3+k)*cw,y))
y=110+4*ch
v.text((15,y+11),'A: original monolithic brush.  B: root-local fold.  C: independently extracted closed/smile shape envelopes with physical depth seating.',font=F(20),fill='#22313c')
v.text((15,y+43),'B and C fail geometry/visual gates. C restores closed ink width; the shared smile carrier still fails the source arch.',font=F(20),fill='#ad3e35')
b.save(D/'combined-eye-comparison.jpg',quality=93,subsampling=0)
# Full-head actual stock camera capture at the same four states and three angles; front row for compact context.
full={k:Image.open(D/f'{k}-full.png').convert('RGB') for k in arms}
fullrec={k:json.loads((D/f'{k}-full.json').read_text()) for k in arms}
assert all(x.size==(1200,2080) for x in full.values())
assert all(fullrec[k]['camera']==fullrec['A']['camera'] for k in arms)
cw,ch=235,306;W=4*cw;H=82+4*ch+55
b=Image.new('RGB',(W,H),'#f6f7f8');v=ImageDraw.Draw(b);v.text((12,12),'Actual full-head context (front view)',font=F(27),fill='#182330')
for j,k in enumerate(['Reference','A original','B root fold','C source targets']):v.text((j*cw+8,55),k,font=F(19),fill='#17212b')
for i,s in enumerate(['open','half','closed','smile']):
 y=82+i*ch
 if s!='half':
  k={'open':0,'closed':1,'smile':2}[s];z=ref.crop((k*724+80,25,k*724+650,680));z.thumbnail((cw,ch-24));b.paste(z,((cw-z.width)//2,y+20))
 v.text((7,y+1),s.upper(),font=F(18),fill='#182330')
 for j,k in enumerate(arms,1):b.paste(full[k].crop((0,i*520,400,(i+1)*520)).resize((cw,ch),Image.Resampling.LANCZOS),(j*cw,y))
v.text((11,82+4*ch+13),'The inherited face is a research carrier, not a finished likeness.',font=F(18),fill='#596673')
b.save(D/'combined-full-comparison.jpg',quality=92,subsampling=0)
save(D/'full-visual.json',{'capture_sha':{k:sha(D/f'{k}-full.png') for k in arms},'receipt_sha':{k:sha(D/f'{k}-full.json') for k in arms},'figure_sha':sha(D/'combined-full-comparison.jpg'),'camera_identical':True,'all_3_angles_captured':True,'front_displayed':True})
