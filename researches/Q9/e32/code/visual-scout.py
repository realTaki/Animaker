"""Actual native distal sleeve cuff source-only visible cavity check, not candidate."""
import sys,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
qa=Path(__import__('os').environ['ANIMAKE_QA']);sys.path.insert(0,str(qa));from posed_glb import PosedGLB;from render_views import Camera,raster,clay
m=PosedGLB(__import__('os').environ['ANIMAKE_AKANE_VRM']);parts={p.name:p for p in m.parts()};d=np.load('private-material3.npz');P=d['P'];F=d['F'];L=d['labels'];f=F[L==1];other=F[L!=1];u=np.unique(f);v=P[u];mn=v[:,0].min();mx=v[:,0].max();cut=mn+.12*(mx-mn);localv=v[v[:,0]<cut];center=np.array([(mn+cut)/2,(localv[:,1].min()+localv[:,1].max())/2,(localv[:,2].min()+localv[:,2].max())/2]);span=.21;S=384
# actual same full native body incl actual glove/etc, excluding selected sleeve for context.
cp=[P];cf=[other];off=len(P)
for nd,_,name,r in m.surfaces():
 if r['material']==3:continue
 p=parts[name];cp.append(p.points);cf.append(p.triangles+off);off+=len(p.points)
cp=np.vstack(cp);cf=np.vstack(cf)
b=Image.new('RGB',(3*384,3*410+50),(244,241,236));dr=ImageDraw.Draw(b);ft=lambda n:ImageFont.load_default(size=n);dr.text((8,6),'Actual Akane real distal armcover cuff | fixed whole-context vs source isolate',font=ft(22),fill='#243749')
res=[]
for k,yaw in enumerate([270,245,295]):
 c=Camera(center,span,yaw,0,size=(S,S));h,ba,de=raster(c(P),f,c.size,False);hc,_,dc=raster(c(cp),cf,c.size,False);vis=(h>=0)&(de>dc+1e-8);img=clay(cp,cf,hc,c);iso=clay(P,f,h,c);img[vis]=iso[vis]*.35+np.array([50,179,217])*.65;end=(h>=0)
 # actual source local distal region pixel positions based actual target source hit, source-only not fitting
 x=np.zeros(h.shape);x[end]=np.einsum('nij,ni->nj',P[f[h[end]]],ba[end])[:,0];loc=end&(x<cut);vloc=loc&vis
 r={'yaw':yaw,'source_visible_local_distal_pixels':int(vloc.sum()),'isolated_local_distal_pixels':int(loc.sum()),'actual_visible_local_fraction':float(vloc.sum()/max(loc.sum(),1))};res.append(r)
 d0=np.full((S,S,3),244,'u1');d0[loc]=iso[loc];d0[vloc]=(d0[vloc]*.4+np.array([46,181,222])*.6).astype('u1')
 for j,u0 in enumerate([img,iso,d0]):b.paste(Image.fromarray(u0),(j*S,50+k*410+25));dr.text((j*S+7,50+k*410+4),f'yaw{yaw} '+['whole context (target blue)','actual source isolate','distal source region'][j],fill='#243749',font=ft(13))
b.save('private-native-cuff-board.jpg',quality=91);Path('cuff-visibility-source-only.json').write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2))
