"""Known native dictionary and actual RGB renderer; no acquisition target labels/distance."""
from pathlib import Path
import hashlib,json,sys,time
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import os
sys.path.insert(0,str(Path(os.environ['ANIMAKE_Q1E8_DEPS'])))
from model import Model
from base.qa.render_views import Camera,raster,clay
D=Path(__file__).resolve().parent
KEYS=('EYE_UP','EYE_DOWN','EYE_BIG'); TRAIN=(0,55); HELD=(-75,-55,-30,30,75)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save_json(p,x): Path(p).write_text(json.dumps(x,indent=2)+'\n')
def save_rgb(p,x): Image.fromarray(x).save(p);return sha(p)
def cue(rgb):
 c=rgb.astype(np.int16);return (c[:,:,0]>=150)&(c[:,:,0]-c[:,:,1]>=70)&(c[:,:,0]-c[:,:,2]>=90)&foreground(rgb)
def foreground(rgb): return np.any(rgb!=240,axis=2)
def masks(rgb):return foreground(rgb),cue(rgb)
def iou(a,b):
 u=(a|b).sum();return float((a&b).sum()/u)if u else 1.
def features(rgb):
 n=rgb.shape[0];a,b=masks(rgb);y,x=np.nonzero(a);v,u=np.nonzero(b)
 if not len(x) or not len(u):raise ValueError('missing cue')
 return np.array([x.min()/n,x.max()/n,y.min()/n,y.max()/n,x.mean()/n,y.mean()/n,len(x)/n**2,u.mean()/n,v.mean()/n,len(u)/n**2])
class Head(Model):
 def __init__(self):
  super().__init__()
  self.ds=np.stack([self.G['shapes'][k]for k in KEYS])
  self.active=np.any(np.linalg.norm(self.ds,axis=2)>1e-7,axis=0)
  self.exact_support=np.any(self.ds!=0,axis=(0,2))
 def points(self,k,w):return self.P+self.ds[KEYS.index(k)]*w
 def params(self,arm,x):
  x=np.asarray(x,float);w=float(x[0]);r=float(.85+.33*x[1]);rho=float(x[2])if arm=='B'else 0.
  return w,r,None if rho==0 else .30/rho
 def rgb(self,P,yaw,ratio,distance,n=256,extra=False):
  c=Camera(self.target,self.span*ratio,yaw,0,(n,n),distance=distance)
  # Project only vertices used by selected head to prevent unrelated body-plane checks.
  q=(P-self.target)@c.axes.T
  k=np.ones(len(P))if distance is None else distance/(distance-q[:,2])
  assert distance is None or np.max(q[np.unique(self.F),2])<distance
  scale=n/c.span*k
  xy=np.c_[n/2+q[:,0]*scale,n/2-q[:,1]*scale,q[:,2]if distance is None else k]
  hit,bc,dep=raster(xy,self.F,c.size,one_sided=False);ok=hit>=0
  bb=bc[ok]
  if distance is not None:
   inv=xy[self.F[hit[ok]],2];bb=bb*inv;bb=bb/bb.sum(1)[:,None]
  uv=np.einsum('ni,nij->nj',bb,self.uv[hit[ok]])
  x=np.clip(np.floor(uv[:,0]*self.tex.shape[1]).astype(int),0,self.tex.shape[1]-1)
  y=np.clip(np.floor((1-uv[:,1])*self.tex.shape[0]).astype(int),0,self.tex.shape[0]-1)
  rgb=np.full(ok.shape+(3,),240,np.uint8);rgb[ok]=self.tex[y,x,:3]
  if not extra:return rgb
  depth=np.full(ok.shape,np.nan);depth[ok]=c.towards(dep[ok])
  return dict(rgb=rgb,depth=depth,actual_mask=ok,clay=clay(P,self.F,hit,c),camera=c.describe())
def board(rows,title,headers,path,cell=198):
 h=72+len(rows)*(cell+28);w=len(headers)*cell+16
 im=Image.new('RGB',(w,h),'#edf1f5');d=ImageDraw.Draw(im);font=lambda s:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',s)
 d.text((8,8),title,font=font(20),fill='#172a40')
 for j,t in enumerate(headers):d.text((8+j*cell,39),t,font=font(15),fill='#25384c')
 for i,(t,pics) in enumerate(rows):
  yy=68+i*(cell+28);d.text((8,yy),t,font=font(14),fill='#25384c')
  for j,q in enumerate(pics):
   img=Image.fromarray(q);img.thumbnail((cell-6,cell));im.paste(img,(8+j*cell,yy+24))
 im.save(path,quality=91);return sha(path)
