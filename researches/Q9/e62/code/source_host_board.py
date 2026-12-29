"""Actual source-neutral accessory + original native known host-only endpoints, no target accessory shape."""""
from pathlib import Path
import zipfile,sys,hashlib,numpy as np,json
from PIL import Image,ImageDraw,ImageFont
from io import BytesIO
import os
R=Path(os.environ['ANIMAKE_Q9E62_REPO']);S=Path(os.environ['ANIMAKE_Q9E62_SRC']);sys.path[:0]=[os.environ['ANIMAKE_Q9E62_DEPS'],str(R)]
from donor_probe import mesh_data,components
from base.qa.render_views import Camera,raster
D=Path(__file__).resolve().parent;Z=S/'private/akane_ver1.0.zip';sha=lambda x:hashlib.sha256(x).hexdigest()
with zipfile.ZipFile(Z)as z:
 raw=z.read(next(n for n in z.namelist()if n.endswith('/PC_akane.fbx')));t=[z.read(next(n for n in z.namelist()if n.endswith('/'+k)))for k in ('EX3_Body1.png','EX3_hair.png','EX3_clothes.png')]
g=mesh_data(raw);tex=[np.asarray(Image.open(BytesIO(x)).convert('RGB'))for x in t];b=g['Body'];cc=components(b['P'],b['F']);ts=np.r_[0,np.cumsum([len(q)-2 for q in b['F']])];IDS=(0,2,3,5,8,9,13,14,17,18,31,34,35,52);ti=np.concatenate([np.concatenate([np.arange(ts[i],ts[i+1])for i in cc[k]['rawFaceIndices']])for k in IDS])
parts=[('Body',ti,b['TM'][ti])]+[(k,np.arange(len(g[k]['T'])),np.ones(len(g[k]['T']),int))for k in ('Hair_ahoge','Hair_back','Hair_front','Hair_side')]+[('C_hairpin',np.arange(len(g['C_hairpin']['T'])),np.full(len(g['C_hairpin']['T']),2,int))]
def scene(key=None):
 P=[];I=[];UV=[];M=[];O=[];n=0
 for name,t,ma in parts:
  if key and name=='C_hairpin':continue
  p=g[name]['P']
  if key and name=='Hair_front':p=p+g[name]['shapes'][key]
  P.append(p);I.append(g[name]['T'][t]+n);UV.append(g[name]['TU'][t]);M.append(ma);O.append(np.full(len(t),name=='C_hairpin',bool));n+=len(p)
 return np.vstack(P),np.vstack(I),np.concatenate(UV),np.concatenate(M),np.concatenate(O)
def draw(scene,y):
 p,f,u,ma,ow=scene;cam=Camera([0,1.34,.025],.36,y,0,(384,384));h,c,d=raster(cam(p),f,cam.size,one_sided=False);ok=h>=0;im=np.full((384,384,3),240,np.uint8)
 for k,t in enumerate(tex):
  v=ok&(ma[np.maximum(h,0)]==k);uv=np.einsum('ni,nij->nj',c[v],u[h[v]]);x=np.clip(np.floor(uv[:,0]*t.shape[1]).astype(int),0,t.shape[1]-1);z=np.clip(np.floor((1-uv[:,1])*t.shape[0]).astype(int),0,t.shape[0]-1);im[v]=t[z,x]
 return im,int((ok&ow[np.maximum(h,0)]).sum())
im=Image.new('RGB',(3*340+16,57+3*365),'#eef2f7');d=ImageDraw.Draw(im);font=lambda n:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',n);d.text((9,8),'Actual source known neutral + original known native host-only geometry (no target pin state)',font=font(18),fill='#24394c')
keys=(None,'hair_front_R_short','hair_front_R_big')
for j,s in enumerate(('source neutral hairpin','known host short (pin omitted)','known host big (pin omitted)')):d.text((9+j*340,38),s,font=font(15),fill='#24394c')
rows=[]
for i,y in enumerate((0,-45,45)):
 yy=60+i*365;d.text((9,yy),f'{y:+d}° actual source ordinary',font=font(15),fill='#24394c')
 for j,k in enumerate(keys):
  a,n=draw(scene(k),y);im.paste(Image.fromarray(a).resize((330,330),Image.Resampling.LANCZOS),(9+j*340,yy+22))
  if k is None:rows.append({'yaw':y,'actualNeutralHairpinVisiblePixels':n})
p=D/'actual-source-known-host-board.jpg';im.save(p,quality=91)
q={'sourceQualificationSHA':sha((D/'source-qualification.json').read_bytes()),'sourceActualTextureSHA':[sha(x)for x in t],'actualOriginalNeutralPinVisible':rows,'actualSourceKnownHostBoardSHA':sha(p.read_bytes()),'scope':'Real source neutral pin and known actual Hair_front source authored host-only endpoints with pin intentionally omitted from host-only display, no authored target pin displacement or fitted candidate.'}
(D/'source-host-visual-qualification.json').write_text(json.dumps(q,indent=2)+'\n');print(q)
