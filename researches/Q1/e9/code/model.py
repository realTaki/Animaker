"""Actual native Akane prior, original textures and canonical accessory side hypotheses with no acquisition sign labels."""
from pathlib import Path
import sys,zipfile,io,json,hashlib,time
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import binary_erosion
import os
R=Path(os.environ['ANIMAKE_Q1E9_REPO']);S=Path(os.environ['ANIMAKE_Q1E9_SRC']);sys.path[:0]=[os.environ['ANIMAKE_Q1E9_DEPS'],str(R)]
from donor_probe import patch_assets,mesh_data,components
from base.qa.render_views import Camera,raster
D=Path(__file__).resolve().parent
PALETTE=np.array([[129,14,14],[214,20,20],[251,114,114]],np.uint8)
HELD=(-20,20,-85,85,160)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save_json(p,x):Path(p).write_text(json.dumps(x,indent=2)+'\n')
def save_rgb(p,x):Image.fromarray(x).save(p);return sha(p)
def inset(a):return a[2:-2,2:-2]
def fg(im):return np.any(im!=240,axis=2)
def pin(im):return (im[:,:,None,:]==PALETTE[None,None,:,:]).all(3).any(2)
def iou(a,b):
 x=(a|b).sum();return float((a&b).sum()/x)if x else 1.
def xor(a,b):return int((a^b).sum())
def local_score(a,b):
 a=inset(a);b=inset(b);am=fg(a);bm=fg(b);u=am|bm
 r=float(np.abs(a.astype(float)-b.astype(float))[u].mean()/255.)if u.any()else 0.;i=iou(am,bm)
 return {'localLoss':r+.5*(1-i),'normalizedRGBMAE':r,'foregroundIoU':i}
def cuequal(rgb,owner):
 q=pin(rgb);truth=owner==1;n=int(q.sum());m=int(truth.sum());j=int((q&truth).sum())
 p=j/n if n else None;r=j/m if m else None
 return {'actualRGBPinPixels':n,'actualSourcePinOwnerPixels':m,'precision':p,'recall':r,'anchorQualified':bool(n>=20 and p is not None and r is not None and p>=.98 and r>=.98)}
def ringqual(rgb,owner):
 y,x=np.nonzero(owner==1);n=rgb.shape[0]
 ok=len(x)>=100 and min(x.min(),y.min())>=2 and max(x.max(),y.max())<=n-3 and fg(inset(rgb)).sum()>1000
 return {'actualSourceVisibleRingPixels':len(x),'actualVisibleRingBBoxXYXY':[int(x.min()),int(y.min()),int(x.max()),int(y.max())]if len(x)else None,'localQualified':bool(ok)}
def board(rows,headers,title,p,cell=204):
 im=Image.new('RGB',(len(headers)*cell+16,75+len(rows)*(cell+28)),'#edf1f6');d=ImageDraw.Draw(im);font=lambda s:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',s);d.text((8,8),title,font=font(20),fill='#26384c')
 for j,t in enumerate(headers):d.text((8+j*cell,40),t,font=font(15),fill='#26384c')
 for i,(t,ps)in enumerate(rows):
  y=72+i*(cell+28);d.text((8,y),t,font=font(14),fill='#26384c')
  for j,x in enumerate(ps):
   q=Image.fromarray(x);q.thumbnail((cell-6,cell));im.paste(q,(8+j*cell,y+24))
 im.save(p,quality=91);return sha(p)
class Native:
 def __init__(self):
  assert sha(S/'private/Akane_1.1_patch.zip')=='26b728809cccd7aa3e8c7746a5b0a4c0dd6528cd22b1e80da375bc14348bed36';raw=patch_assets()[0]['PC_akane.fbx'];self.FBXSHA=hashlib.sha256(raw).hexdigest();assert self.FBXSHA=='6dc8bfd74835e482f625a6a27843d2780a898153fef5a0a51de060bfe476e926'
  self.g=mesh_data(raw)
  names=('EX3_Body1.png','EX3_hair.png','EX3_clothes.png','EX3_Body2(SiroinoSotai).png','C_undertights.png')
  with zipfile.ZipFile(S/'private/akane_ver1.0.zip')as z:rawtex=[z.read(next(n for n in z.namelist()if n.endswith('/'+f)))for f in names]
  self.texSHA=[hashlib.sha256(b).hexdigest()for b in rawtex];assert self.texSHA==['7a1a93b649d068a484737fad499f6cfb496a502bd2498d582cee916094f1fe7b','8c95df3b7f604d94f51f5406d3aaed91bd44c6f9b1b36b8f2b9553d18f1f7c1b','bff2f7e8d32a0b84c26624202e9c4d07f70bc904beaa3e5a691c870547a36406','a2db5b41c1baa8267b1c0f4736c8726e03d8fe773b9cdfe654c77498e270c0ed','1f4bfce4d4eb2e7d2a12fae0073b5aaca078d468775bee8d4db783355f156ae5']
  self.tex=[np.asarray(Image.open(io.BytesIO(b)).convert('RGB'))for b in rawtex]
  src=self.g['Body'];cc=components(src['P'],src['F']);ts=np.r_[0,np.cumsum([len(q)-2 for q in src['F']])];IDS=(0,2,3,5,8,9,13,14,17,18,31,34,35,52);tri=np.concatenate([np.concatenate([np.arange(ts[k],ts[k+1])for k in cc[i]['rawFaceIndices']])for i in IDS])
  self.head=self.combine([('Body',tri,[0,1],0)]+[(k,None,[1],0)for k in ('Hair_ahoge','Hair_back','Hair_front','Hair_side','dog_ear')]+[('C_hairpin',None,[2],1)])
  self.legBase=self.combine([('SiroinoSotai_PC',None,[3],0),('C_inner',None,[4],0)]+[(k,None,[2],0)for k in ('C_armcover','C_jacket','C_legcover','C_sandal','C_seal','C_underwear')])
  ring=self.g['C_legring'];self.sourceRing=(ring['P'].copy(),ring['T'].copy(),ring['TU'].copy())
  assert len(ring['P'])==80 and len(ring['T'])==120 and np.all(ring['P'][:,0]<0)
 def combine(self,parts):
  P=[];F=[];UV=[];M=[];O=[];start=0
  for name,ti0,texmap,mark in parts:
   z=self.g[name];ti=np.arange(len(z['T']))if ti0 is None else ti0;P.append(z['P']);F.append(z['T'][ti]+start);UV.append(z['TU'][ti]);M.append(np.asarray(texmap)[z['TM'][ti]]);O.append(np.full(len(ti),mark));start+=len(z['P'])
  return np.vstack(P),np.vstack(F),np.concatenate(UV),np.concatenate(M),np.concatenate(O)
 @staticmethod
 def reflect(ring):
  p,i,u=ring;q=p.copy();q[:,0]=-q[:,0];return q,i[:,[0,2,1]].copy(),u[:,[0,2,1],:].copy()
 def canonical_template(self):return self.reflect(self.sourceRing)if np.mean(self.sourceRing[0][:,0])<0 else tuple(x.copy()for x in self.sourceRing)
 def candidate_ring(self,side):
  r=self.canonical_template();assert side in(-1,1);return r if side==1 else self.reflect(r)
 def leg(self,ring=None):
  p,f,u,m,o=self.legBase;q,i,uv=self.sourceRing if ring is None else ring
  return np.vstack((p,q)),np.vstack((f,i+len(p))),np.concatenate((u,uv)),np.r_[m,np.full(len(i),2)],np.r_[o,np.ones(len(i),int)]
 def render(self,obj,yaw,which,extra=False,n=384):
  P,F,U,M,O=obj;center,span=([0,1.33,.035],.35)if which=='head'else([0,.61,.02],.36);cam=Camera(center,span,yaw,0,(n,n));xy=cam(P);h,bc,dep=raster(xy,F,cam.size,one_sided=False);ok=h>=0
  owner=np.full(h.shape,-1,int);owner[ok]=O[h[ok]];im=np.full((n,n,3),240,np.uint8)
  for k,x in enumerate(self.tex):
   v=ok&(M[np.maximum(h,0)]==k);uv=np.einsum('ni,nij->nj',bc[v],U[h[v]]);xx=np.clip(np.floor(uv[:,0]*x.shape[1]).astype(int),0,x.shape[1]-1);yy=np.clip(np.floor((1-uv[:,1])*x.shape[0]).astype(int),0,x.shape[0]-1);im[v]=x[yy,xx]
  return (im,owner)if extra else im
