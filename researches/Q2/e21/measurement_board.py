"""Actual rendered 2D source-only measurement visualization; no target P or hidden landmarks."""
from pathlib import Path
import json,sys,numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent
from identity_model import Identity,TRAIN
from measurements import mask_stats,measure
m=Identity();o=json.loads((D/'observations/observation-lock.json').read_text());H=270;W=270;F=lambda n:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',n)
n={y:m.render(m.P,y)for y in TRAIN};nv=measure(n[0]['masks'],n[90]['masks'])
data=[('Neutral',n,nv)]
for c,r in o['actualSourceCases'].items():
 d={}
 for y in TRAIN:
  a={}
  for k,q in r['views'][str(y)].items():
   if k=='actualVisibleWinningAlphaUnder128':continue
   p=D/f'observations/{c}-{y}-{"rgb"if k=="rgbSHA"else k}.png';a[k]=np.asarray(Image.open(p))if k=='rgbSHA'else np.asarray(Image.open(p))>0
  d[y]={'rgb':a.pop('rgbSHA'),'masks':a}
 data.append((c,d,r['actualTrainSourceMeasurementsPx']))
B=Image.new('RGB',(W*5,90+2*(H+40)),'#eef1f4');d=ImageDraw.Draw(B);d.text((10,8),'Sick native anterior · actual sparse visible measurements on real source render',font=F(25),fill='#20384e');d.text((10,46),'Cyan: actual measured contour rows; blue: observed iris/brow/mark centers. Source only; not true hidden 3D landmarks.',font=F(17),fill='#20384e')
for i,(c,d0,vals)in enumerate(data):
 a=[(vals[k]-nv[k])**2 for k in vals if k.startswith('outline')and vals[k]is not None];b=[(vals[k]-nv[k])**2 for k in vals if k.startswith('semantic')and vals[k]is not None]
 d.text((i*W+4,72),f'{c} · outer {np.sqrt(np.mean(a)):.2f}px · local {np.sqrt(np.mean(b)):.2f}px',font=F(15),fill='#20384e')
 for j,y in enumerate(TRAIN):
  im=Image.fromarray(d0[y]['rgb']);dr=ImageDraw.Draw(im);ms=d0[y]['masks']
  for row in ([280,350,370,400]if y==0 else[280,339,380,400]):
   xs=np.flatnonzero(ms['outer'][row])
   if len(xs):
    x1,x2=(xs[0],xs[-1])if y==0 else(xs[0],xs[0]+16);dr.line((x1,row,x2,row),fill='#168d9d',width=2);dr.ellipse((x1-3,row-3,x1+3,row+3),fill='#168d9d')
  groups=['iris_pos','iris_neg','brow_pos','brow_neg','nose','mouth']if y==0 else['iris_pos','brow_pos','lid_pos']
  for k in groups:
   p=mask_stats(ms[k],6)
   if p:
    x0,y0=p['x'],p['y'];dr.ellipse((x0-4,y0-4,x0+4,y0+4),outline='#1451bf',width=2);dr.line((x0-8,y0,x0+8,y0),fill='#1451bf',width=2)
  yy=90+j*(H+40);B.paste(im.resize((W,H)),(i*W,yy));d.text((i*W+5,yy+H+7),f'{y:+}° actual source',font=F(15),fill='#20384e')
B.save(D/'results/actual-source-measurement-board.jpg',quality=91,optimize=True)
