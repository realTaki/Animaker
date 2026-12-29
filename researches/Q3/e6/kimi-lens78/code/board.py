from pathlib import Path
import json
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from source import load,Camera,raster,clay
from posed_glb import PosedGLB
D=Path(__file__).resolve().parent;q=json.load(open(D/'train/packet.json'));cfg=q['camera'];S=cfg['size'];_,_,truth,_=load();models={'source':truth[78]}
for k in 'AB':
 p=list(PosedGLB(D/f'candidate-private/{k}.glb').parts())[0];models[k]=(p.points,p.triangles)
font=lambda s:ImageFont.load_default(size=s);b=Image.new('RGB',(3*330,3*375+70),(246,242,236));g=ImageDraw.Draw(b);g.text((8,5),'PRIVATE actual Kimi leaf78 / matched fitted section geometry',font=font(22),fill='#273849');g.text((8,36),'source / A four-view envelope / B parabolic lens, actual clay and native wire',font=font(14),fill='#273849')
for j,(yaw,pitch)in enumerate([(172.5,0),(125,0),(115,-20)]):
 c=Camera(cfg['center_m'],cfg['span_m'],yaw,pitch,size=(S,S));P,F=models['source'];x0=c(P);bbox=(max(0,int(x0[:,0].min())-24),max(0,int(x0[:,1].min())-24),min(S,int(x0[:,0].max())+25),min(S,int(x0[:,1].max())+25))
 for k,(n,(p,f))in enumerate(models.items()):
  h,_,_=raster(c(p),f,c.size,False);im=Image.fromarray(clay(p,f,h,c));dd=ImageDraw.Draw(im);X=c(p);vis=np.unique(h[h>=0]);es=np.stack([f[vis][:,[0,1]],f[vis][:,[1,2]],f[vis][:,[2,0]]],axis=1).reshape(-1,2);es=np.unique(np.sort(es,axis=1),axis=0)
  for a,z in es:dd.line([tuple(X[a,:2]),tuple(X[z,:2])],fill=(69,86,97),width=1)
  im=im.crop(bbox);im.thumbnail((310,335));b.paste(im,(k*330+12,j*375+74));g.text((k*330+12,j*375+58),f'{n} {yaw}° / {pitch:+}°',font=font(13),fill='#273849')
b.save(D/'private-held-native-wire.jpg',quality=92)
