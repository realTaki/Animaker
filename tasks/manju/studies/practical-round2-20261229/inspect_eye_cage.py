from pathlib import Path
import numpy as np,sys,json
from PIL import Image,ImageDraw,ImageFont
sys.path.insert(0,__import__('os').path.expandvars('${ANIMAKE_DONOR_WORK}'));from donor_probe import *
D=Path(__file__).parent
d=mesh_data(patch_assets()[0]['PC_akane.fbx'])['Body'];cs=components(d['P'],d['F']);P=d['P'];f=d['T'];Tmap=np.repeat(np.arange(len(d['F'])),[len(q)-2 for q in d['F']]);f=f[np.isin(Tmap,cs[0]['rawFaceIndices'])]
s=12000; xmin=.005;ymax=1.305; im=Image.new('RGB',(920,900),'white');dr=ImageDraw.Draw(im)
xy=lambda p: ((p[0]-xmin)*s,(ymax-p[1])*s)
use=f[(P[f][:,:,0].mean(1)>.008)&(P[f][:,:,0].mean(1)<.077)&(P[f][:,:,1].mean(1)>1.23)&(P[f][:,:,1].mean(1)<1.292)&(P[f][:,:,2].mean(1)>.035)]
for z in sorted(use,key=lambda f:P[f,2].mean()):
 q=P[z];depth=np.clip((q[:,2].mean()-.035)/(.105-.035),0,1);v=int((1-depth)*140+95);dr.polygon([xy(p)for p in q],fill=(v,v,255),outline=(40,40,50))
for v in np.unique(use):
 p=P[v];x,y=xy(p)
 if x>=0 and y>=0 and y<900:
  dr.ellipse((x-2,y-2,x+2,y+2),fill='red');dr.text((x+4,y-8),str(v),fill='black')
im.save(D/'donor-eye-native-index.jpg',quality=95)
