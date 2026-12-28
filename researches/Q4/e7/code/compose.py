"""One actual snapshot board: no redraw of source mesh, only existing native screenshots and recorded metrics."""
from pathlib import Path
import json,math
import numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent;O=D/'evaluation';P=json.loads((O/'physical-result.json').read_text());Nv=json.loads((O/'native-verification.json').read_text())
def font(n,b=False):
 path='/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold' if b else '')+'.ttf';return ImageFont.truetype(path,n)
def main():
 W=1320;H=1968;I=Image.new('RGB',(W,H),(18,25,34));d=ImageDraw.Draw(I);fg=(240,244,250);muted=(170,184,200);gold=(237,181,90);blue=(96,180,217)
 def text(x,y,s,n=20,b=False,c=fg):d.text((x,y),s,font=font(n,b),fill=c)
 text(23,16,'Q4/e7  |  Actual native walk contact',34,True)
 text(23,59,'Pilot R194 walk → Willow R46b  •  exact shared bind, original skin and geometry',22)
 text(23,91,'A exact rest-axis transfer   |   B bounded central-forefoot IK   |   identical root travel / original shoe geometry',19,c=muted)
 text(23,119,'Actual Blender 5.2.6 LTS: eight selected lower-limb meshes, not full character. Floor is y = 0.',19,c=muted)
 labels=[('A | side','A','side'),('B | side','B','side'),('A | oblique','A','oblique'),('B | oblique','B','oblique')]
 for col,(title,_,_) in enumerate(labels):text(11+330*col,151,title,22,True,blue if col%2==0 else gold)
 y=187
 rows=[(3,'Right central support'),(44,'Left central support'),(51,'Left fade out'),(80,'Right fade in')]
 for i,title in rows:
  rr=P['held'][i];side='r' if i in (3,80) else 'l';q=rr['sides'][side];text(12,y,f'{title}  ·  {rr["time"]:.3f}s  ·  material gap A {1000*q["arms"]["A"]["meanAbsNormalGapMetres"]:.2f} / B {1000*q["arms"]["B"]["meanAbsNormalGapMetres"]:.2f} mm',18,True)
  y+=28
  for c,(_,arm,mode) in enumerate(labels):
   im=Image.open(O/'native'/f'{arm}-{i}-{mode}.png').convert('RGB');assert im.size==(320,340);I.paste(im,(5+330*c,y))
  y+=347
 # 187+4*375=1687. A compact true aggregate bar chart and diagnostic rather than an unreadable separate plot.
 d.rounded_rectangle((9,1689,W-9,H-12),radius=13,fill=(28,38,52))
 text(22,1703,'Held 20 central-stance midpoints · 50 independent material patch faces',21,True)
 for k,key,title,mx in [(0,'tangentRMSMetres','Tangential RMS (mm)',1.),(1,'normalMeanAbsMetres','Mean absolute floor gap (mm)',8.)]:
  x=24+k*460;z=1739;text(x,z,title,18,True)
  for b,arm,c in [(0,'A',blue),(1,'B',gold)]:
   v=1000*P['allCore'][arm][key];yy=z+31+b*38;text(x,yy,arm,17,True,c);d.rounded_rectangle((x+30,yy+4,x+30+max(3,int(310*v/mx)),yy+22),radius=4,fill=c);text(x+345,yy,f'{v:.3f}',18)
 text(950,1739,'Strict overall: FAIL',22,True,gold)
 text(950,1773,'5 core reach saturations',17,c=fg)
 text(950,1801,'0.8185 m/s correction jump',17,c=fg)
 text(950,1829,'No new strict crossings',17,c=fg)
 text(24,1855,'A already has sub-millimetre slip; B mainly corrects the offset of the rigid footwear.',21,c=fg)
 text(24,1885,'Original geometry, skin, root and other channels exact · 9 posed strict-pair checks · stock mesh max error 1.56 μm',18,c=muted)
 text(24,1916,'Central stance only. Reach/temporal guards failed; static screenshots cannot establish motion smoothness.',18,c=muted)
 I.save(O/'actual-native-comparison.jpg',quality=92,subsampling=0,optimize=True)
if __name__=='__main__':main()
