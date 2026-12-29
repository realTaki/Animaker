from pathlib import Path
import json,hashlib,numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent;r=json.loads((D/'evaluation.json').read_text());red=json.loads((D/'reduction-receipt.json').read_text());stock=Image.open(D/'stock.png').convert('RGB');names=['PC-original-copy','PC-13000','PC-12126','Mobile-original-copy'];labels=['Original PC 16,704T','Protected PC 13,000T','Guard-limited PC 12,126T','Official Mobile 3,500T']
font=lambda n:ImageFont.load_default(size=n)
n=250;w=n*4;header=112;labels0=['Actual native glTF material / fixed front','Actual native glTF material / oblique','Actual geometry clay / front','Actual visible triangle wire / front','Actual native combined elbow+knee+finger pose','Actual posed visible triangle wire / oblique']
im=Image.new('RGB',(w,header+len(labels0)*(n+24)+86),'#f7f4ee');d=ImageDraw.Draw(im);d.text((8,4),'CC0 SiroinoSotai | actual semantic budget comparison',font=font(25),fill='#203240');d.text((8,34),'Same actual source rest/pose and cameras; official Mobile is a distinct authored mesh.',font=font(15),fill='#203240');d.text((8,57),'PC 13k preserves protected detail; 12,126T shows excessive body faceting. No source rewrite.',font=font(15),fill='#203240')
for j,label in enumerate(labels):
 d.text((j*n+5,86),label,font=font(15),fill='#203240')
 for i,lab in enumerate(labels0):
  y=header+i*(n+24)
  if j==0:d.text((8,y+3),lab,font=font(15),fill='#203240')
  if i in [0,1,4]:
   col={0:0,1:1,4:3}[i];p=stock.crop((320*col,320*j,320*(col+1),320*(j+1)))
  elif i in [2,3]:p=Image.open(D/f'frames/{names[j]}-rest-0-{"clay"if i==2 else "wire"}.png')
  else:p=Image.open(D/f'frames/{names[j]}-Combined_L-45-wire.png')
  im.paste(p.convert('RGB').resize((n,n),Image.Resampling.LANCZOS),(j*n,y+24))
y=header+len(labels0)*(n+24)+5
for j,nm in enumerate(names):
 if j==0:
  t='Source PC baseline';q='38 rest / 92 combined strict'
 else:
  rr=r['state_metrics']['rest'][nm];p=r['state_metrics']['Combined_L'][nm]
  t=f"Rest RMS vs PC {rr['surface_vs_PC']['RMS_mm']:.3f}mm";q=f"{rr['strict_pairs']} rest / {p['strict_pairs']} combined strict"
 d.text((j*n+5,y),t,font=font(14),fill='#203240');d.text((j*n+5,y+23),q,font=font(13),fill='#203240')
d.text((8,y+53),'All PC copies: 98 morphs, 4 UV sets, 60 source bind joints; 3 originally NaN skin-weight rows repaired in copies.',font=font(15),fill='#203240')
im.save(D/'actual-body-comparison.jpg',quality=90,subsampling=0)
# User-friendly 4 arms x 3 rows summary.
w=1100;n=250;im=Image.new('RGB',(w,112+3*(n+24)+70),'#f7f4ee');d=ImageDraw.Draw(im)
d.text((10,4),'SiroinoSotai | preserve bends, reduce broad surfaces',font=font(25),fill='#203240')
d.text((10,34),'Original CC0 source vs two guarded PC copies vs official Mobile, real native glTF',font=font(15),fill='#203240')
d.text((10,57),'Recommended high-detail option: 13k; 12.1k over-compresses torso and thigh.',font=font(16),fill='#203240')
for j,nm in enumerate(names):
 x=j*275;d.text((x+6,84),labels[j],font=font(17),fill='#203240')
 for i,lab in enumerate(['Actual original neutral material / fixed front','Native triangulated wire / fixed front','Actual native combined motion / fixed oblique']):
  y=112+i*(n+24)
  if j==0:d.text((7,y+4),lab,font=font(15),fill='#203240')
  if i==1:p=Image.open(D/f'frames/{nm}-rest-0-wire.png')
  else:
   col=0 if i==0 else 3;p=stock.crop((320*col,320*j,320*(col+1),320*(j+1)))
  im.paste(p.convert('RGB').resize((n,n),Image.Resampling.LANCZOS),(x+12,y+24))
 y=112+3*(n+24)+4
 if j:
  rr=r['state_metrics']['rest'][nm];val=rr['surface_vs_PC']['RMS_mm'];avg=np.mean([z['IoU']for q in r['state_metrics'].values()for z in q[nm]['silhouette_vs_PC'].values()])
  d.text((x+6,y),f"Rest RMS {val:.3f}mm",font=font(16),fill='#203240');d.text((x+6,y+23),f"All-pose mask IoU {avg*100:.2f}%",font=font(15),fill='#203240')
 else:d.text((x+6,y),'Source comparison baseline',font=font(15),fill='#203240')
im.save(D/'actual-user-comparison.jpg',quality=92,subsampling=0)
for x in ['actual-user-comparison.jpg','actual-body-comparison.jpg','actual-joint-comparison.jpg']:print(x,hashlib.sha256((D/x).read_bytes()).hexdigest())
