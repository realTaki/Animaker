from pathlib import Path
import os
import sys,json
import numpy as np
from PIL import Image,ImageDraw,ImageFont
R=Path(os.environ['ANIMAKE_REPO']).resolve();sys.path.insert(0,str(R/'base/qa'));from posed_glb import PosedGLB;from render_views import Camera,raster,clay
D=Path(__file__).resolve().parent;PRE=Path(os.environ['ANIMAKE_LOD_PRIVATE_QUALIFICATION']).resolve();SOURCE=Path(os.environ['ANIMAKE_AKANE_VRM']).resolve();q=np.load(PRE/'private-native-hair.npz');s=PosedGLB(SOURCE);parts=s.parts();cam=json.load(open(PRE/'feature-qualification.json'))['camera'];C=cam['center_m'];span=cam['span_m'];S=cam['size'];p0=next(p for p in parts if p.name=='Body/1');P0=p0.points[q['source_raw_index']];F0=q['F'];models={'source':(P0,F0)}
for k in 'AB':
 p=next(x for x in PosedGLB(D/f'candidate-private/{k}-native.glb').parts()if x.name=='Body/1');models[k]=(p.points,p.triangles)
ctxP=[];ctxF=[];off=0
for p in parts:
 if p.name=='Body/1':continue
 u,ir=np.unique(p.triangles,return_inverse=True);ctxP.append(p.points[u]);ctxF.append(ir.reshape(-1,3)+off);off+=len(u)
cp=np.vstack(ctxP);cf=np.vstack(ctxF);W=370
b=Image.new('RGB',(3*W+24,2*W+100),(247,243,238));g=ImageDraw.Draw(b);ft=lambda n:ImageFont.load_default(size=n);g.text((14,7),'Native visible hair wire | equal final triangle budget',font=ft(24),fill='#233949');g.text((14,43),'Original topology vs source endpoint QEM, fixed actual held views; only visible hair edges drawn',font=ft(14),fill='#233949')
for i,t in enumerate(['Original 10,945T','A proportional 8,001T','B source-feature 8,001T']):g.text((i*W+12,77),t,font=ft(16),fill='#233949')
for j,yaw in enumerate([22.5,157.5]):
 c=Camera(C,span,yaw,0,size=(S,S))
 for i,(k,(p,f))in enumerate(models.items()):
  pp=np.vstack([p,cp]);ff=np.vstack([f,cf+len(p)]);xyz=c(pp);hit,bary,_=raster(xyz,ff,c.size,False);im=clay(pp,ff,hit,c);mask=(hit>=0)&(hit<len(f));tri=xyz[f,0:2];e=np.stack([np.linalg.norm(tri[:,1]-tri[:,2],axis=1),np.linalg.norm(tri[:,2]-tri[:,0],axis=1),np.linalg.norm(tri[:,0]-tri[:,1],axis=1)],1);a=abs((tri[:,1,0]-tri[:,0,0])*(tri[:,2,1]-tri[:,0,1])-(tri[:,1,1]-tri[:,0,1])*(tri[:,2,0]-tri[:,0,0]));alt=a[:,None]/np.maximum(e,1e-9);dist=(bary[mask]*alt[hit[mask]]).min(1);wire=np.zeros_like(mask);wire[mask]=dist<.72;im[wire]=(im[wire]*.32+np.array([60,84,104])*.68).astype('u1')
  tile=Image.fromarray(im).resize((W-12,W-12));b.paste(tile,(i*W+12,j*W+100))
b.save(D/'actual-held-wire.jpg',quality=92)
