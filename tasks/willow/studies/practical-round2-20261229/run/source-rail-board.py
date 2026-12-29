from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
import json,colorsys,numpy as np
D=Path(__file__).resolve().parent.parent;J=json.loads((D/'run/source-traced-rails-v4c.json').read_text());L=J['locks']
srcs=['head0','head90','head270','body000','body270','body180']
paths={'head0':'sheet-head-000.png','head90':'sheet-head-090.png','head270':'sheet-head-270.png','body000':'sheet-body-000.png','body270':'sheet-body-270.png','body180':'sheet-body-180.png'}
labels=['Front crown, fringe, cheek turns','Left profile side crown','Right profile side crown','Full-front side curl paths','Full side near-neck inner paths','Rear primary seven broad waves + underlayer']
font=lambda n:ImageFont.load_default(size=n)
tw,th=500,550;board=Image.new('RGB',(tw*3,2*(th+28)+65),(247,244,238));dr=ImageDraw.Draw(board);dr.text((8,5),'Willow V4 | actual source named paired rail observations',font=font(24),fill='#233648');dr.text((8,38),'Observed/inferred 2D traces, not known 3D correspondence. Stable names and source pixels preserved in JSON.',font=font(14),fill='#233648')
for i,k in enumerate(srcs):
 im=Image.open(D/'source'/paths[k]).convert('RGB');d=ImageDraw.Draw(im,'RGBA')
 for j,l in enumerate(L):
  if l['source']!=k:continue
  c=tuple(round(255*x)for x in colorsys.hsv_to_rgb(j*.61803%1,.85,.75));p=l.get('rail_pairs')or [[[a,y],[b,y]]for y,a,b in l['rows']]
  p=np.array(p,float);p[:,:,0]-=710 if k=='body270' else 0
  a,b=p[:,0,:],p[:,1,:];cent=(a+b)/2
  for x in [a,b]:d.line([tuple(z)for z in x],fill=(*c,175),width=2)
  d.line([tuple(z)for z in cent],fill=(*c,255),width=2)
  for z in cent:d.ellipse((z[0]-1.4,z[1]-1.4,z[0]+1.4,z[1]+1.4),fill=(*c,210))
  z=cent[0];d.text((z[0]+2,z[1]),str(j+1),font=font(10),fill=(*c,255))
 im.thumbnail((tw-16,th-6),Image.Resampling.LANCZOS);x=(i%3)*tw;y=65+(i//3)*(th+28);dr.text((x+8,y+5),labels[i],font=font(15),fill='#243648');board.paste(im,(x+(tw-im.width)//2,y+28))
board.save(D/'run/v4c-actual-source-rail-board.jpg',quality=93,subsampling=0)
