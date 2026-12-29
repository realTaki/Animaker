from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent;H=D/'held-private';ft=lambda n:ImageFont.load_default(size=n);r=json.load(open(D/'result.json'));ar=json.load(open(D/'reduction-result.json'));A=r['arms']['A']['aggregate'];B=r['arms']['B']['aggregate']
# Actual color from original native UV atlas projected on actual posed source/candidate hair; other carrier clay.
W,H0=380,380;b=Image.new('RGB',(W*3+24,H0*4+112),(246,243,237));g=ImageDraw.Draw(b);g.text((14,7),'Akane native hair | Where do the triangles go?',font=ft(25),fill='#22394a');g.text((14,42),'Original native UV atlas projection · actual held views and native joint controls · not full MToon',font=ft(15),fill='#22394a')
for i,t in enumerate(['Source · 10,945T','A · proportional QEM · 8,001T','B · source-feature QEM · 8,001T']):g.text((i*W+13,80),t,font=ft(17),fill='#22394a')
sel=[('rest',0,'Rest 22.5°'),('rest',3,'Rest 157.5°'),('rest',8,'Rest 135° / +18°'),('spring_control_plus',6,'Native root control + / 292.5°')]
for j,(state,idx,label)in enumerate(sel):
 y=112+j*H0;g.text((13,y),label,font=ft(14),fill='#42556b')
 for i,k in enumerate(['source','A','B']):
  p=Image.open(H/f'{state}-{idx}-{k}-actual-atlas.png').convert('RGB');p.thumbnail((W-18,H0-30),Image.Resampling.LANCZOS);b.paste(p,(i*W+13,y+22))
b.save(D/'actual-held-comparison.jpg',quality=91)
# Actual source/A/B clay + crop around silhouette, 2 held angles native mesh comparison.
b2=Image.new('RGB',(W*3+24,H0*2+105),(246,243,237));g2=ImageDraw.Draw(b2);g2.text((14,7),'Actual native hair clay | same held camera, source / A / B',font=ft(22),fill='#22394a')
for i,t in enumerate(['Source 10,945T','Proportional A 8,001T','Adaptive B 8,001T']):g2.text((i*W+13,68),t,font=ft(16),fill='#22394a')
for j,(state,idx,_)in enumerate(sel[:2]):
 for i,k in enumerate(['source','A','B']):
  p=Image.open(H/f'{state}-{idx}-{k}-clay.png').convert('RGB');p.thumbnail((W-18,H0-16));b2.paste(p,(i*W+13,90+j*H0))
b2.save(D/'actual-held-clay.jpg',quality=92)
