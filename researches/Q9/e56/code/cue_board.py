"""Actual already-acquired ordinary source PNG evidence only; no geometry, solver or new render."""
from pathlib import Path
import json,hashlib,numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent
r=json.loads((D/'evaluated/evaluation.json').read_text())
n=320;im=Image.new('RGB',(4*(n+5)+16,70+3*(n+42)),'#edf1f6');d=ImageDraw.Draw(im);font=lambda s:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',s)
d.text((8,10),'Actual +90° source observations | existing native ON vs original author OFF | RGB vs outline cue',font=font(21),fill='#24394c')
for j,x in enumerate(('known original neutral','actual source authored OFF','ordinary RGB difference >4','actual silhouette XOR')):d.text((8+j*(n+5),42),x,font=font(15),fill='#24394c')
a=np.asarray(Image.open(D/'observations/neutral-90.png').convert('RGB'))
for i,(name,row)in enumerate(r['caseResults'].items()):
 b=np.asarray(Image.open(D/'observations'/f'{name}-90.png').convert('RGB'));rgb=np.max(abs(a.astype(np.int16)-b.astype(np.int16)),axis=2)>4;sil=np.any(a!=240,axis=2)^np.any(b!=240,axis=2)
 rr=np.full_like(a,247);rr[rgb]=[20,155,189];ss=np.full_like(a,247);ss[sil]=[235,106,71]
 yy=70+i*(n+42);d.text((8,yy),f"{row['actualSourceClip']} | real RGB changed {rgb.sum():d}px, silhouette {sil.sum():d}px",font=font(15),fill='#24394c')
 for j,x in enumerate((a,b,rr,ss)):im.paste(Image.fromarray(x).resize((n,n),Image.Resampling.NEAREST),(8+j*(n+5),yy+24))
f=D/'evaluated/actual-source-cue-board.jpg';im.save(f,quality=91)
print(hashlib.sha256(f.read_bytes()).hexdigest())
