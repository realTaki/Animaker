"""Actual original source-native known body+garment dictionary and ordinary RGB occlusion renderer."""
from pathlib import Path
import sys,json,hashlib,zipfile,io,time
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import binary_erosion
import os
R=Path(os.environ['ANIMAKE_Q9E48_REPO']);S=Path(os.environ['ANIMAKE_Q9E48_SRC']);sys.path[:0]=[os.environ['ANIMAKE_Q9E48_DEPS'],str(R)]
from donor_probe import patch_assets,mesh_data,components
from base.qa.render_views import Camera,raster
D=Path(__file__).resolve().parent
KEYS=('Chest_L','Chest_M','Chest_Slim','Spine_L','Spine_M','Shoulder_Slim','UpperArm_L')
TRAIN=(0,90);HELD=(-90,-45,45,135,-135);CENTER=[0,.95,.025];SPAN=.52
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save_json(p,x):Path(p).write_text(json.dumps(x,indent=2)+'\n')
def save_rgb(p,x):Image.fromarray(x).save(p);return sha(p)
def classes(im):
 q=im.astype(np.int16);bg=np.all(q==240,axis=2)
 return ((q[:,:,0]>=155)&(q[:,:,0]-q[:,:,2]>=9)&(q[:,:,0]-q[:,:,1]>=3)&~bg,(q.max(2)<=145)&~bg)
def inside(a):return a[2:-2,2:-2]
def boundary_area(a):return int(inside(a&~binary_erosion(a,np.ones((3,3),bool))).sum())
def iou(a,b):
 a,b=inside(a),inside(b);return float((a&b).sum()/(a|b).sum())if (a|b).any()else 1.
def xor(a,b):return int(inside(a^b).sum())
def measure(a,b):
 a,b=inside(a),inside(b);n=int(a.sum());k=int(b.sum());j=int((a&b).sum())
 return {'ordinaryCuePixels':n,'actualOwnerPixels':k,'precision':j/n if n else None,'recall':j/k if k else None}
class Body:
 def __init__(self):
  assert sha(S/'private/Akane_1.1_patch.zip')=='26b728809cccd7aa3e8c7746a5b0a4c0dd6528cd22b1e80da375bc14348bed36';raw=patch_assets()[0]['PC_akane.fbx'];self.FBXSHA=hashlib.sha256(raw).hexdigest();assert self.FBXSHA=='6dc8bfd74835e482f625a6a27843d2780a898153fef5a0a51de060bfe476e926'
  g=mesh_data(raw);b=g['SiroinoSotai_PC'];c=g['C_inner'];ids=components(c['P'],c['F'])[0]['rawVIndices'];ti=np.flatnonzero(np.isin(c['T'],ids).all(1))
  assert len(b['P'])==8435 and len(b['T'])==16732 and len(ids)==1814 and len(ti)==3506
  self.body_n=len(b['P']);self.body_t=len(b['T']);self.garment_ids=ids;self.P=np.vstack((b['P'],c['P'][ids]));self.F=np.vstack((b['T'],np.searchsorted(ids,c['T'][ti])+self.body_n));self.UV=np.concatenate((b['TU'],c['TU'][ti]));self.owner=np.r_[np.zeros(self.body_t,int),np.ones(len(ti),int)]
  self.ds=np.stack([np.vstack((b['shapes'][k],c['shapes'][k][ids]))for k in KEYS]);self.active=np.any(np.linalg.norm(self.ds,axis=2)>1e-7,axis=0);self.exact_support=np.any(self.ds!=0,axis=(0,2))
  with zipfile.ZipFile(S/'private/akane_ver1.0.zip')as z:
   tx=[z.read(next(n for n in z.namelist()if n.endswith('/'+f)))for f in ('EX3_Body2(SiroinoSotai).png','C_undertights.png')]
  self.texSHA=[hashlib.sha256(a).hexdigest()for a in tx];assert self.texSHA==['a2db5b41c1baa8267b1c0f4736c8726e03d8fe773b9cdfe654c77498e270c0ed','1f4bfce4d4eb2e7d2a12fae0073b5aaca078d468775bee8d4db783355f156ae5']
  a=[np.asarray(Image.open(io.BytesIO(v)).convert('RGBA'))for v in tx];assert all(np.all(x[:,:,3]==255)for x in a);self.tex=[x[:,:,:3]for x in a]
 def points(self,k,w):return self.P+w*self.ds[KEYS.index(k)]
 def render(self,P,yaw,n=256,extra=False):
  cam=Camera(CENTER,SPAN,yaw,0,(n,n));p=cam(P);h,bc,dep=raster(p,self.F,cam.size,one_sided=False);ok=h>=0
  own=np.full(h.shape,-1,int);own[ok]=self.owner[h[ok]];im=np.full((n,n,3),240,np.uint8)
  for k,x in enumerate(self.tex):
   v=own==k;uv=np.einsum('ni,nij->nj',bc[v],self.UV[h[v]]);xx=np.clip(np.floor(uv[:,0]*x.shape[1]).astype(int),0,x.shape[1]-1);yy=np.clip(np.floor((1-uv[:,1])*x.shape[0]).astype(int),0,x.shape[0]-1);im[v]=x[yy,xx]
  return (im,own,h)if extra else im
 def visible_body_vertex_ids(self,hit):
  h=inside(hit);i=np.unique(h[(h>=0)&(h<self.body_t)]);return np.unique(self.F[i])
def source_qual(im,own):
 s,c=classes(im);a=measure(s,own==0);b=measure(c,own==1)
 ok=all(x['ordinaryCuePixels']>1000 and x['precision'] is not None and x['recall'] is not None and x['precision']>=.98 and x['recall']>=.98 for x in (a,b))
 return {'actualOrdinaryRGBSkin':a,'actualOrdinaryRGBGarment':b,'sourceQualified':bool(ok)}
def norm(a,b):
 e=np.linalg.norm(a-b,axis=1)*1000;return {'N':len(e),'RMSMM':float(np.sqrt(np.mean(e*e))),'p95MM':float(np.percentile(e,95)),'maxMM':float(e.max())}if len(e)else {'N':0,'RMSMM':None,'p95MM':None,'maxMM':None}
def board(rows,headers,title,p,cell=230):
 im=Image.new('RGB',(len(headers)*cell+16,75+len(rows)*(cell+28)),'#edf1f6');d=ImageDraw.Draw(im);font=lambda s:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',s);d.text((8,8),title,font=font(20),fill='#26384c')
 for j,t in enumerate(headers):d.text((8+j*cell,40),t,font=font(15),fill='#26384c')
 for i,(t,ps)in enumerate(rows):
  y=72+i*(cell+28);d.text((8,y),t,font=font(14),fill='#26384c')
  for j,x in enumerate(ps):
   q=Image.fromarray(x);q.thumbnail((cell-6,cell));im.paste(q,(8+j*cell,y+24))
 im.save(p,quality=91);return sha(p)
