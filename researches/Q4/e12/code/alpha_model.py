"""Actual native Sick source and declared material-aware orthographic diagnostic. No target labels or reference state read."""
from pathlib import Path
import sys,zipfile,io,json,hashlib,numpy as np
from PIL import Image,ImageDraw,ImageFont
R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path[:0]=['${ANIMAKE_AUTHORIZED_NATIVE_SOURCE_ROOT}',str(R)]
from donor_probe import mesh_data,components
from base.qa.render_views import Camera,raster,_runs
from base.qa.strict_crossing_gate import exact
D=Path(__file__).resolve().parent;Z=Path('${ANIMAKE_AUTHORIZED_NATIVE_SOURCE_ROOT}/private/Sick_v1.1.zip')
KEYS=('Option_Cheek1','Option_Cheek2','Option_Shadow1','Option_Shadow2','Option_tear')
DEV='Option_Cheek1';TRAIN=(0,45);HELD=(-65,-45,-25,25,65)
CUT=.001
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save_json(p,x):Path(p).write_text(json.dumps(x,indent=2)+'\n')
def save_rgb(p,x):Image.fromarray(x).save(p);return sha(p)
def linear(x):
 x=np.asarray(x,float)/255.;return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
def encoded(x):
 x=np.clip(x,0,1);v=np.where(x<=.0031308,12.92*x,1.055*x**(1/2.4)-.055);return np.rint(v*255).astype(np.uint8)
class Head:
 def __init__(self):
  assert sha(Z)=='6748f6429066febdb889021279dd23df7208e83c905dc027c4d9fb43fc28fab8'
  with zipfile.ZipFile(Z)as z:
   raw=z.read(next(n for n in z.namelist()if n.endswith('/Sick.fbx')));tx=z.read(next(n for n in z.namelist()if n.endswith('/Face_Color.png')))
  self.FBXSHA=hashlib.sha256(raw).hexdigest();self.atlasSHA=hashlib.sha256(tx).hexdigest()
  assert self.FBXSHA=='320ed1613cef3ff2aba3445ece04839eb4ff9d210a00071d13f809d795a2c074'and self.atlasSHA=='acea5e291caf5875340005f9473770912449bfac8e07d62bad7a23fed59b943d'
  self.g=mesh_data(raw)['Body'];assert self.g['mat']==['Face','Translucent']
  self.P=self.g['P'];self.I=self.g['T'];self.UV=self.g['TU'];self.tm=self.g['TM'];self.tex=np.asarray(Image.open(io.BytesIO(tx)).convert('RGBA'))
  assert len(self.P)==10286 and len(self.I)==18234 and np.array_equal(np.bincount(self.tm),[12332,5902])
  self.ds=np.stack([self.g['shapes'][k]for k in KEYS]);self.active=np.any(np.linalg.norm(self.ds,axis=2)>1e-7,axis=0);self.exact_support=np.any(self.ds!=0,axis=(0,2))
  self.cc=components(self.P,self.g['F']);p=self.P[self.cc[0]['rawVIndices']];self.center=(p.min(0)+p.max(0))/2;self.span=float(np.ptp(p,axis=0).max()*1.2)
  ts=np.r_[0,np.cumsum([len(q)-2 for q in self.g['F']])];self.owner=np.full(len(self.I),-1,int)
  for j,c in enumerate(self.cc):
   ix=np.concatenate([np.arange(ts[k],ts[k+1])for k in c['rawFaceIndices']]);assert np.all(self.owner[ix]==-1);self.owner[ix]=j
  assert np.all(self.owner>=0)
  self.opaque=np.flatnonzero(self.tm==0);self.trans=np.flatnonzero(self.tm==1)
 def points(self,k,w):return self.P+w*self.ds[KEYS.index(k)]
 def lookup(self,tri,bc):
  uv=np.einsum('ni,nij->nj',bc,self.UV[tri]);xx=np.clip(np.floor(uv[:,0]*self.tex.shape[1]).astype(int),0,self.tex.shape[1]-1);yy=np.clip(np.floor((1-uv[:,1])*self.tex.shape[0]).astype(int),0,self.tex.shape[0]-1);return self.tex[yy,xx]
 def fragments(self,P,yaw,n):
  c=Camera(self.center,self.span,yaw,0,(n,n));xy=c(P)
  h,bc,depth=raster(xy,self.I[self.opaque],c.size,one_sided=True);ok=h>=0;base=np.full((n,n,3),240,np.uint8);base[ok]=self.lookup(self.opaque[h[ok]],bc[ok])[:,:3]
  # Enumerate actual front-facing transparent fragments on pixel centres. Same scan conversion as the canonical opaque path, without reduction to nearest.
  tr=self.trans;p=xy[self.I[tr]]
  area=(p[:,1,0]-p[:,0,0])*(p[:,2,1]-p[:,0,1])-(p[:,1,1]-p[:,0,1])*(p[:,2,0]-p[:,0,0])
  lo=np.maximum(np.ceil(p[:,:,:2].min(1)-.5),0).astype(int);hi=np.minimum(np.floor(p[:,:,:2].max(1)-.5),[n-1,n-1]).astype(int)
  ids=np.flatnonzero((area<-1e-12)&(hi>=lo).all(1));run,y=_runs(lo[ids,1],hi[ids,1]-lo[ids,1]+1);t=ids[run]
  left,right=np.full(len(t),np.inf),np.full(len(t),-np.inf)
  for j in range(3):
   a,b=p[t,j],p[t,(j+1)%3];d=b[:,1]-a[:,1]
   with np.errstate(divide='ignore',invalid='ignore'):f=(y+.5-a[:,1])/d
   on=(d!=0)&(f>=-1e-9)&(f<=1+1e-9);x=a[on,0]+f[on]*(b[on,0]-a[on,0]);left[on],right[on]=np.minimum(left[on],x),np.maximum(right[on],x)
  ok0=right>=left;t,y,left,right=t[ok0],y[ok0],left[ok0],right[ok0]
  x0=np.maximum(np.ceil(left-.5-1e-7),0).astype(int);x1=np.minimum(np.floor(right-.5+1e-7),n-1).astype(int);o=x1>=x0;t,y,x0,count=t[o],y[o],x0[o],(x1-x0+1)[o]
  run,x=_runs(x0,count);tt,yy=t[run],y[run];a,b,c0=p[tt,0],p[tt,1],p[tt,2];px,py,s=x+.5,yy+.5,area[tt]
  u=((c0[:,0]-b[:,0])*(py-b[:,1])-(c0[:,1]-b[:,1])*(px-b[:,0]))/s
  v=((a[:,0]-c0[:,0])*(py-c0[:,1])-(a[:,1]-c0[:,1])*(px-c0[:,0]))/s
  z=u*a[:,2]+v*b[:,2]+(1-u-v)*c0[:,2];at=yy*n+x;oq=z>depth.ravel()[at]+1e-10
  at,z,tt,bc=at[oq],z[oq],tr[tt[oq]],np.c_[u,v,1-u-v][oq]
  rgba=self.lookup(tt,bc);keep=rgba[:,3]/255.>=CUT;at,z,tt,rgba=at[keep],z[keep],tt[keep],rgba[keep]
  # Stable far-to-near geometric order, triangle index tie-break. Duplicate shared-edge samples in same component at identical depth collapse.
  order=np.lexsort((tt,z,at));at,z,tt,rgba=at[order],z[order],tt[order],rgba[order]
  tie=(at[1:]==at[:-1])&(np.abs(z[1:]-z[:-1])<1e-9)
  same=self.owner[tt[1:]]==self.owner[tt[:-1]]
  cross_ties=int(np.sum(tie&~same));same_ties=int(np.sum(tie&same))
  retain=np.r_[True,~(tie&same)]if len(at)else np.zeros(0,bool)
  at,z,tt,rgba=at[retain],z[retain],tt[retain],rgba[retain]
  ccount=np.bincount(at,minlength=n*n);support=ccount>0
  stats={'actualActiveFragments':len(at),'actualVisiblePixels':int(support.sum()),'actualMultipleLayerPixels':int((ccount>1).sum()),'actualMaximumLayerCount':int(ccount.max()),'actualSameComponentDepthDuplicateFragmentsRemoved':same_ties,'actualDistinctComponentDepthTieCount':cross_ties,'actualPartialAlphaFragments':int(np.sum(rgba[:,3]<255)),'actualOpaqueDepthPixels':int(ok.sum())}
  return dict(base=base,at=at,z=z,tri=tt,rgba=rgba,count=ccount,stats=stats)
def composite_ref(f):
 """Independent scalar reference: actual source RGBA, sRGB-linear premultiplied over, in ascending observed depth."""
 c=linear(f['base']).reshape(-1,3);s=linear(f['rgba'][:,:3]);al=f['rgba'][:,3].astype(float)/255.
 for i,p in enumerate(f['at']):c[p]=s[i]*al[i]+c[p]*(1-al[i])
 return encoded(c.reshape(f['base'].shape))
def composite_fast(f,threshold=None,representative_opacity=1.):
 """Shared candidate forward. A optional binary cutout, B continuous source alpha. Exact same sorted sample support."""
 out=linear(f['base']).reshape(-1,3);at=f['at'];rgba=f['rgba'];alpha=rgba[:,3].astype(float)/255.
 if not len(at):return f['base'].copy()
 starts=np.r_[0,np.flatnonzero(at[1:]!=at[:-1])+1];cnt=np.diff(np.r_[starts,len(at)])
 rank=np.arange(len(at))-np.repeat(starts,cnt);rgb=linear(rgba[:,:3])
 if threshold is not None:alpha=(alpha>=threshold).astype(float)*float(representative_opacity)
 for k in range(int(cnt.max())):
  ix=np.flatnonzero(rank==k);a=alpha[ix,None];out[at[ix]]=rgb[ix]*a+out[at[ix]]*(1-a)
 return encoded(out.reshape(f['base'].shape))
def roi(src,neutral):
 changed=np.max(np.abs(src.astype(np.int16)-neutral.astype(np.int16)),axis=2)>=4
 head=np.any(neutral!=240,axis=2)|np.any(src!=240,axis=2)
 return changed,head
def loss(src,pred,neutral):
 ch,head=roi(src,neutral);q=np.abs(src.astype(float)-pred.astype(float))/255.
 return float(q[ch].mean()+.25*q[head].mean())if ch.any()and head.any()else None
def board(rows,headers,title,p,cell=216):
 im=Image.new('RGB',(len(headers)*cell+16,75+len(rows)*(cell+28)),'#edf1f6');d=ImageDraw.Draw(im);font=lambda s:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',s);d.text((8,8),title,font=font(20),fill='#26384c')
 for j,t in enumerate(headers):d.text((8+j*cell,40),t,font=font(15),fill='#26384c')
 for i,(t,ps)in enumerate(rows):
  y=72+i*(cell+28);d.text((8,y),t,font=font(14),fill='#26384c')
  for j,x in enumerate(ps):
   q=Image.fromarray(x);q.thumbnail((cell-6,cell));im.paste(q,(8+j*cell,y+24))
 im.save(p,quality=91);return sha(p)
