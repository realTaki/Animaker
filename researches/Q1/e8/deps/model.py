"""Native exact CC0 source acquisition and declared 2D observation model. No target pose or hidden truth imported here."""
from pathlib import Path
import os,sys,hashlib,json,io,zipfile,numpy as np,cv2
from PIL import Image
D=Path(__file__).resolve().parent;S=Path(os.environ['ANIMAKE_Q1E8_SRC']);R=Path(os.environ['ANIMAKE_Q1E8_REPO']);sys.path[:0]=[str(D),str(R)]
from donor_probe import patch_assets,mesh_data,components
from base.qa.render_views import Camera,raster,clay,visible_edges
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
sha_bytes=lambda b:hashlib.sha256(b).hexdigest()
KEYS=['A','E','O','EYE_BIG','EYE_Narrowed1','EYE_Narrowed2','EYE_close','PUPIL_round','eyebrows_top','eyebrows_under']
IDS=[0,2,3,5,8,9,13,14,17,18,31,34,35,52]
TRAIN=[0,90];HELD=[-30,30,-60,60,-90]
# Compare genuine same native geometry at fixed neutral framing, actual original texture lookup (no Unity shader/lighting).
class Model:
 def __init__(self):
  raw=patch_assets()[0]['PC_akane.fbx'];assert sha_bytes(raw)=='6dc8bfd74835e482f625a6a27843d2780a898153fef5a0a51de060bfe476e926'
  self.G=mesh_data(raw)['Body'];self.cc=components(self.G['P'],self.G['F']);self.P=self.G['P'];self.allF=self.G['T'];self.rawSHA=sha_bytes(raw);self.basis=np.stack([self.G['shapes'][k]for k in KEYS])
  ts=np.r_[0,np.cumsum([len(q)-2 for q in self.G['F']])];self.componentTI={i:np.concatenate([np.arange(ts[j],ts[j+1])for j in c['rawFaceIndices']])for i,c in enumerate(self.cc)}
  self.ti=np.concatenate([self.componentTI[i]for i in IDS]);self.owner=np.concatenate([np.full(len(self.componentTI[i]),i,int)for i in IDS]);self.F=self.allF[self.ti];self.uv=self.G['TU'][self.ti];assert np.all(self.G['TM'][self.ti]==0)
  with zipfile.ZipFile(S/'private/akane_ver1.0.zip')as z:tx=z.read(next(n for n in z.namelist()if n.endswith('/TEX/EX3_Body1.png')))
  self.tex=np.asarray(Image.open(io.BytesIO(tx)).convert('RGB'));self.textureSHA=sha_bytes(tx)
  v=self.P[self.cc[0]['rawVIndices']];self.target=(v.min(0)+v.max(0))/2;self.span=np.ptp(v,axis=0).max()*1.4;self.size=(384,384)
 def camera(self,yaw):return Camera(self.target,self.span,yaw,0,self.size)
 def points(self,w):return self.P+np.einsum('k,kij->ij',np.asarray(w),self.basis)
 def render(self,p,yaw,extra=False):
  rr=self.camera(yaw);xyz=rr(p);hit,bary,depth=raster(xyz,self.F,rr.size,one_sided=False);ok=hit>=0;owner=np.full(ok.shape,-1,int);owner[ok]=self.owner[hit[ok]]
  uv=np.einsum('ij,ijk->ik',bary[ok],self.uv[hit[ok]]);x=np.clip(np.floor(uv[:,0]*self.tex.shape[1]).astype(int),0,self.tex.shape[1]-1);y=np.clip(np.floor((1-uv[:,1])*self.tex.shape[0]).astype(int),0,self.tex.shape[0]-1);im=np.full((*ok.shape,3),240,np.uint8);im[ok]=self.tex[y,x,:3]
  # Visible source-assisted anatomical ID masks; no target triangle/XYZ correspondence enters fitter. All are occlusion-resolved winner pixels.
  yy,xx=np.ogrid[:384,:384];dark=(im[:,:,0]<220)&(im[:,:,1]<150)&(im[:,:,2]<165)&ok
  mouth=dark&(yy>=269)&(yy<324)
  # In frontal view, confine mouth to central actual neutral mouth region; side views only vertical gate and leftmost face half (rightward nose when yaw negative).
  if yaw==0:mouth=mouth&(xx>=124)&(xx<260)
  elif yaw>0:mouth=mouth&(xx<210)
  else:mouth=mouth&(xx>174)
  nasal=dark&(yy>=235)&(yy<269)
  if yaw==0:nasal=nasal&(xx>=175)&(xx<209)
  elif yaw>0:nasal=nasal&(xx<120)
  else:nasal=nasal&(xx>264)
  fs={'silhouette':ok,'lid':np.isin(owner,[8,9]),'iris':np.isin(owner,[13,14,17,18]),'brow':np.isin(owner,[34,35]),'mouth':mouth,'nose':nasal}
  return {'masks':fs,'rgb':im,'hit':hit,'depth':depth,'owner':owner,'clay':clay(p,self.F,hit,rr),'wire':visible_edges(xyz,self.F,depth,self.span*.001)}if extra else {'masks':fs,'rgb':im}
