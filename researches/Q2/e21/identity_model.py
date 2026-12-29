"""Known native Sick CC0 anterior shape prior; five signed artist-pair controls.
No actual target native coefficients or mesh read here."""
from pathlib import Path
import sys,json,hashlib,zipfile,io,numpy as np,cv2
from PIL import Image
D=Path(__file__).resolve().parent;S=Path('${ANIMAKE_CC0_SOURCE_ROOT}');R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path[:0]=[str(S),str(R)]
from donor_probe import raw_zip,mesh_data,components
from base.qa.render_views import Camera,raster,clay,visible_edges
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
PAIRS=[('Option_Contour_Wide','Option_Contour_Narrow'),('Option_Jaw_Long','Option_Jaw_Short'),('Option_Nose_Up','Option_Nose_Down'),('Eye_Size_Wide','Eye_Size_Narrow'),('Eye_Position_Up','Eye_Position_Down')]
NAMES=['contour','jaw','noseHeight','eyeWidth','eyeSeatHeight'];TRAIN=[0,90];HELD=[-30,30,-60,60,-90]
IDS=[0,3,6,7,8,9,12,13,20,21,26,28,30,31,32,33,34,35,36,37,38,39,40,64]
class Identity:
 def __init__(self):
  raw=raw_zip('Sick_v1.1.zip','Sick.fbx');self.rawSHA=hashlib.sha256(raw).hexdigest();assert self.rawSHA=='320ed1613cef3ff2aba3445ece04839eb4ff9d210a00071d13f809d795a2c074'
  self.G=mesh_data(raw)['Body'];self.P=self.G['P'];self.allF=self.G['T'];self.cc=components(self.P,self.G['F']);self.delta=np.stack([[self.G['shapes'][k]for k in pair]for pair in PAIRS])
  ts=np.r_[0,np.cumsum([len(q)-2 for q in self.G['F']])];self.componentTI={i:np.concatenate([np.arange(ts[q],ts[q+1])for q in c['rawFaceIndices']])for i,c in enumerate(self.cc)};self.ti=np.concatenate([self.componentTI[i]for i in IDS]);self.owner=np.concatenate([np.full(len(self.componentTI[i]),i,int)for i in IDS]);self.F=self.allF[self.ti];self.uv=self.G['TU'][self.ti];assert np.all(self.G['TM'][self.ti]==0)
  # Real source native body Face material and original atlas. Texture alpha is audited; only selected opaque anatomy visible.
  with zipfile.ZipFile(S/'private/Sick_v1.1.zip')as z:tx=z.read(next(k for k in z.namelist()if k.endswith('/Face_Color.png')))
  self.textureSHA=hashlib.sha256(tx).hexdigest();self.tex=np.asarray(Image.open(io.BytesIO(tx)).convert('RGBA'))
  p=self.P[self.cc[0]['rawVIndices']];self.target=(p.min(0)+p.max(0))/2;self.span=np.ptp(p,axis=0).max()*1.26;self.size=(480,480)
  self.skin=self.cc[0]['rawVIndices'];self.sourceFaceT=len(self.F);self.sel=np.unique(self.F)
  self.irisPos=next(i for i in [12,13]if self.P[self.cc[i]['rawVIndices'],0].mean()>0);self.irisNeg=25-self.irisPos
  self.browPos=next(i for i in [33,34]if self.P[self.cc[i]['rawVIndices'],0].mean()>0);self.browNeg=67-self.browPos
  self.lidPos=next(i for i in [20,21]if self.P[self.cc[i]['rawVIndices'],0].mean()>0);self.lidNeg=41-self.lidPos
 def camera(self,y):return Camera(self.target,self.span,y,0,self.size)
 def points(self,w):
  w=np.asarray(w,float);return self.P+np.einsum('k,kij->ij',np.maximum(w,0),self.delta[:,0])+np.einsum('k,kij->ij',np.maximum(-w,0),self.delta[:,1])
 def render(self,P,y,extra=False):
  C=self.camera(y);xyz=C(P);hit,bary,dep=raster(xyz,self.F,C.size,one_sided=False);ok=hit>=0;owner=np.full(ok.shape,-1,int);owner[ok]=self.owner[hit[ok]]
  uv=np.einsum('ij,ijk->ik',bary[ok],self.uv[hit[ok]]);x=np.clip(np.floor(uv[:,0]*self.tex.shape[1]).astype(int),0,self.tex.shape[1]-1);yy=np.clip(np.floor((1-uv[:,1])*self.tex.shape[0]).astype(int),0,self.tex.shape[0]-1)
  rgb=np.full((*ok.shape,3),240,np.uint8);rgb[ok]=self.tex[yy,x,:3];alpha=np.full(ok.shape,255,np.uint8);alpha[ok]=self.tex[yy,x,3]
  masks={'outer':ok,'iris_pos':owner==self.irisPos,'iris_neg':owner==self.irisNeg,'brow_pos':owner==self.browPos,'brow_neg':owner==self.browNeg,'lid_pos':owner==self.lidPos,'lid_neg':owner==self.lidNeg,'nose':owner==64}
  # Visible dark source mouth pigment in known neutral oral face region. Fixed source-native region from mouth position, no target landmark.
  # Determine mouth vertical window via fixed native coordinates; only actual visible skin/inside selected oral & paint region.
  y0=int(round(C(np.array([[0,1.119,0]]))[0,1]));y1=int(round(C(np.array([[0,1.095,0]]))[0,1]));XX,YY=np.meshgrid(np.arange(480),np.arange(480));dark=(rgb[:,:,0]<230)&(rgb[:,:,1]<205)&(rgb[:,:,0].astype(int)-rgb[:,:,1].astype(int)>8)&ok&(YY>=y0)&(YY<y1)
  # Broad fixed front-centered mouth width or profile-anterior region.
  sx=np.sin(np.radians(y));center=240-130*sx;hw=85-30*abs(sx);dark&=(XX>=center-hw)&(XX<center+hw)
  masks['mouth']=dark
  if extra:return {'rgb':rgb,'alpha':alpha,'masks':masks,'dep':dep,'hit':hit,'owner':owner,'clay':clay(P,self.F,hit,C),'wire':visible_edges(xyz,self.F,dep,.0005)}
  return {'rgb':rgb,'alpha':alpha,'masks':masks}
