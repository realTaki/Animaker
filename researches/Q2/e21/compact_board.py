"""Compact crop of the already rendered immutable actual e21 board, no renderer or geometry change."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import json,hashlib
D=Path(__file__).resolve().parent;p=D/'results/actual-identity-comparison.jpg';r=json.loads((D/'results/evaluation.json').read_text());assert hashlib.sha256(p.read_bytes()).hexdigest()==r['boards'][p.name]
s=Image.open(p);w0,h0=215,250;W=330;H=330;B=Image.new('RGB',(3*W,115+2*(H+29)),'#eef1f4');d=ImageDraw.Draw(B);f=lambda n:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',n)
d.text((10,8),'Actual eye-seat identity recovery — same partial head, same cameras',font=f(27),fill='#23384e')
d.text((10,46),'Measured outer contour: 0px change. Visible iris Y: +12.50px. A cannot identify it; B can.',font=f(20),fill='#23384e')
for j,(n,lab)in enumerate([(0,'Author true eye-seat down'),(2,'A: contours only (neutral)'),(3,'B: contour + visible dimensions')]):
 d.text((j*W+5,91),lab,font=f(17),fill='#23384e')
 for i,(k,name)in enumerate([(0,'0° train'),(3,'+30° genuinely held')]):
  x=k*w0;y=95+(3*4+n)*(h0+25);tile=s.crop((x,y,x+w0,y+h0)).resize((W,H));yy=115+i*(H+29);B.paste(tile,(j*W,yy));d.text((j*W+5,yy+H+4),name,font=f(15),fill='#23384e')
B.save(D/'results/actual-eye-seat-compact.jpg',quality=93,optimize=True)
