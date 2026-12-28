from pathlib import Path
import sys,numpy as np
from PIL import Image,ImageDraw,ImageFont
D,O,R=map(Path,sys.argv[1:4]);saved=sys.argv;sys.argv=['renderer',str(R),str(D)]
src=(D/'render-board.py').read_text().split('# Full actual 5 source frames',1)[0];exec(compile(src,'same actual renderer definitions','exec'),globals());sys.argv=saved
p=D/'manju-rebuild.glb';q=O/'manju-semantic-reduced.glb'
head=lambda n:n.split('/')[0] in ('head','eye.R','eye.L','mouth')
A=load(p,filter=head);B=load(q,filter=head);Af=load(p);Bf=load(q)
W=900;H=1000;out=Image.new('RGB',(W,H),'white');dr=ImageDraw.Draw(out);font=ImageFont.load_default(size=18);small=ImageFont.load_default(size=13)
dr.text((7,4),'Actual visible indexed wire | fixed physical cameras',font=font,fill='#203451')
for row,(model,full,title) in enumerate([(A,False,'Before | protected facial loops'),(B,False,'Reduced | exact face loops, crown simplified'),(Af,True,'Before | layered hair/arm panels'),(Bf,True,'Reduced | selected rings / roots / tips')]):
 for col,yaw in enumerate((0,90,180)):
  if full:a=render(model,yaw,[0,1.385,0],.72,(225,295))
  else:a=render(model,yaw,[0,5.36*.273,0],350/285*.273,(225,295))
  pic=a['clay'].copy();pic[a['wire']]=[30,108,143]
  out.paste(Image.fromarray(pic),(col*300,28+row*242));dr.text((col*300+4,254+row*242),f'{title} | {yaw}',font=small,fill='#1c2633')
out.save(O/'topology-before-after.jpg',quality=93)
