"""Capture real source train RGB and masks only, no component labels."""
from pathlib import Path
import numpy as np,json,sys
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).parent
# Reuse explicit same source cut extraction; does not calculate component IDs.
sys.path.insert(0,str(D.parent/'q3-cluster-real-v1'))
# Avoid import module-name collisions: exact independent local clip from original source transform.
sys.path.insert(0,str(D.parent/'q3-real-v1'))
from raster import private_local
P,F=private_local(D.parent/'private-tail-source.npz');V=[];G=[];cache={};cut=-.08
def add(q):
 k=tuple(np.round(q,10))
 if k not in cache:cache[k]=len(V);V.append(q)
 return cache[k]
for f in F:
 p=P[f];r=[]
 for a,b in zip(p,np.roll(p,-1,axis=0)):
  da,db=cut-a[1],cut-b[1]
  if da>=0:r.append(a)
  if da*db<0:
   q=a+da/(da-db)*(b-a);q[1]=cut;r.append(q)
 if len(r)<3:continue
 for i in range(1,len(r)-1):
  q=np.array([r[0],r[i],r[i+1]])
  if np.linalg.norm(np.cross(q[1]-q[0],q[2]-q[0]))>1e-11:
   ids=list(map(add,q))
   if len(set(ids))==3:G.append(ids)
V=np.asarray(V);V[:,1]+=.16;G=np.asarray(G,np.int32)
# Ensure local photometry imported from current isolated directory, not prior root.
sys.path.insert(0,str(D))
from photometry import SIZE,SC,TRAIN,camera,render,color
for i,ang in enumerate(TRAIN):
 m,z,n=render(V,G,camera(*ang));Image.fromarray(m.astype(np.uint8)*255).save(D/f'train/mask-{i:02}.png')
 rgb=Image.fromarray(color(m,n,[-.45,.65,.85]));rgb.save(D/f'train/rgb-{i:02}.png')
 # Additional annotated grid image of same RGB; no ID data.
 dr=ImageDraw.Draw(rgb);font=ImageFont.truetype('DejaVuSans.ttf',10)
 for y in [46,54,62,72,84,104,130,160,200,260,320]:
  dr.line((30,y,370,y),fill=(85,145,175),width=1);dr.text((3,y-5),str(y),font=font,fill='black')
 for x in range(60,360,20):
  dr.line((x,0,x,399),fill=(218,213,218),width=1);dr.text((x-8,3),str(x),font=font,fill='black')
 rgb.save(D/f'annotation/grid-{i:02}.png')
(D/'train/cameras.json').write_text(json.dumps(dict(size=SIZE,scale=SC,angles=TRAIN,cameras=[camera(*a).tolist()for a in TRAIN],rootY=.08,queryRows=[46,54,62,72,84,104,130,160,200,260,320],scope='actual real source neutral RGB and mask, no connected labels/geometry stored'),indent=1))
