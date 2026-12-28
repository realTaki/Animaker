"""Compose real matched-source/common-clay evidence of the one negative and
one local repair. No geometry generation, no re-render."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent;ST=D.parent.parent;F=[0,45,86,115,138,176];W,H=310,360
ims=[Image.open(p).convert('RGB')for p in [D/'native-complete-actual.png',D/'cranial2/native-complete-actual.png',D/'rear3/native-complete-actual.png']]
c=Image.new('RGB',(6*W,4*(H+24)),'#f8f7f3');d=ImageDraw.Draw(c)
labels=['ACTUAL SOURCE','V1 actual complete clay, sharp vertical transition','C2 actual cranial fill clay, rejected new brow band','R3 actual rear-only curvature clay, scoped seam improvement']
for r,l in enumerate(labels):
 y=r*(H+24);d.text((8,y+3),l,fill='#18243c',font=ImageFont.load_default())
 for j,f in enumerate(F):
  q=Image.open(D/f'source-f{f:03d}.png'if f in(45,115)else ST/'source'/f'crop-f{f:03d}.png').convert('RGB')if r==0 else ims[r-1].crop((j*W,H,(j+1)*W,2*H))
  c.paste(q,(j*W,y+24))
c.thumbnail((1500,1230));c.save(D/'three-variant-actual-clay.jpg',quality=93)
