"""Actual source/B separate native same camera frames and measured scoped renderer results."""
from pathlib import Path
import json
import numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).parent;J=lambda f:json.load(open(D/f));r=J('result.json')
font='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';bold='/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf'
def F(n,b=False):return ImageFont.truetype(bold if b else font,n)
def txt(d,p,s,n=18,b=False,c='#172a39'):d.text(p,s,font=F(n,b),fill=c)
def img(frame,n):return Image.fromarray(np.load(D/'held-render'/f'{frame}.npz')['color'][:,:,:3]).resize((n,n),Image.Resampling.LANCZOS)
R=r['actualHeldRows'];P=24;n=260;W=4*(n+8)+2*P;H=2*(n+57)+334
a=Image.new('RGB',(W,H),'#f5f7fa');d=ImageDraw.Draw(a)
txt(d,(P,16),'Reversible Willow draw batching: 215 to 55 calls',38,True)
txt(d,(P,67),'74.42% fewer actual stock draws; all original 326,632 triangles and independently editable source owners kept.',21)
for i,jj in enumerate([(0,2),(4,7)]):
 y=105+i*(n+57)
 for j,k in enumerate(jj):
  x=R[k]
  for m,arm in enumerate(('Original','Batch')):
   xx=P+(2*j+m)*(n+8);txt(d,(xx,y),x['actualCase']['id']+' / '+arm,20,True);a.paste(img(x['actualSourceFrame']if m==0 else x['actualBatchFrame'],n),(xx,y+29))
y=105+2*(n+57)+3
for i,(lab,vv) in enumerate([('Original source draws','215'),('Actual batch draws','55'),('Pixels changed (8 pairs)','0'),('Temporary CPU arrays','+7.93 MB')]):
 x=P+i*(n+8);d.rounded_rectangle((x,y,x+n,y+96),radius=12,fill='#e7edf2');txt(d,(x+13,y+10),lab,17,True);txt(d,(x+13,y+39),vv,32,True,c='#165f76')
txt(d,(P,y+116),'Actual warm median combined CPU/SW frame: 222.7 -> 139.3 ms; render 94.35 -> 17.40 ms.',22,True)
txt(d,(P,y+152),'7/7. Source visibility/material/mesh/parent/posed rest exact after removing all 24 temporary meshes.',20,True)
txt(d,(P,y+186),'Stock opaque preview only. Extra retained CPU arrays; not a GPU benchmark, artist edit merge, or default.',18)
a.save(D/'actual-batch-compact.jpg',quality=95,subsampling=0)
n=238;W=4*(n+8)+2*P;H=4*(n+32)+130
a=Image.new('RGB',(W,H),'#f5f7fa');d=ImageDraw.Draw(a)
txt(d,(P,15),'Actual original / temporary batch, eight fixed native poses',30,True)
txt(d,(P,54),'All paired complete native world arrays and RGBA pixels exactly identical; original body geometry kept.',18)
for ii,k in enumerate(range(8)):
 x=P+(ii%4)*(n+8)
 for arm in range(2):
  y=86+((ii//4)*2+arm)*(n+32);rr=R[k];txt(d,(x,y),rr['actualCase']['id']+' / '+('source'if arm==0 else'batch'),17,True);a.paste(img(rr['actualSourceFrame']if arm==0 else rr['actualBatchFrame'],n),(x,y+23))
txt(d,(P,H-30),'16 separate actual stock native renders of full source / reversible render batch. No source deletion or held rerun.',17)
a.save(D/'actual-batch-all.jpg',quality=93,subsampling=0)
