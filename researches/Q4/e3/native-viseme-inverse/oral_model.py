"""Known original Akane native viseme basis, fixed local-mouth raster. No target true pose imported."""
from pathlib import Path
import sys,json,hashlib,numpy as np,cv2
from PIL import Image
D=Path(__file__).resolve().parent;E20=Path('${ANIMAKE_HISTORICAL_E20_SOURCE}');sys.path.insert(0,str(E20))
from model import Model
from base.qa.render_views import Camera,raster,clay,visible_edges
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
TRAIN=[0,90];HELD=[-30,30,-60,60,-90]
class Oral:
 def __init__(self):
  self.m=Model();self.P=self.m.P;self.F=self.m.F;self.allF=self.m.allF;self.cc=self.m.cc;self.k=[x for x in json.loads((D/'results/native-qualification.json').read_text())['actual15VisemeRoster']if x!='vrc.v.sil'];assert len(self.k)==14
  self.delta=np.stack([self.m.G['shapes'][k]for k in self.k])
  # Original native actual dental piece center as known source prior and 75mm physical local crop.
  vv=self.P[self.cc[31]['rawVIndices']];self.target=(vv.min(0)+vv.max(0))/2;self.span=.075;self.size=(384,384)
  self.shell=np.array(self.cc[0]['rawVIndices']);self.outer=self.shell[(self.P[self.shell,1]>1.235)|(abs(self.P[self.shell,0])>.035)]
  self.eye=np.unique(np.concatenate([self.cc[i]['rawVIndices']for i in [8,9,13,14,17,18,34,35]]));self.tongue=np.array(self.cc[5]['rawVIndices']);self.teeth=np.array(self.cc[31]['rawVIndices'])
  assert np.array_equal(self.delta[:,self.eye],np.zeros_like(self.delta[:,self.eye]))
  assert np.array_equal(self.delta[:,self.tongue],np.zeros_like(self.delta[:,self.tongue]))
  # Original tiny native numerical skin deltas retained explicitly; no arbitrary vertex pruning.
  assert np.max(np.linalg.norm(self.delta[:,self.outer],axis=2))<=1e-6
 def camera(self,yaw):return Camera(self.target,self.span,yaw,0,self.size)
 def points(self,w):return self.P+np.einsum('k,kij->ij',np.asarray(w),self.delta)
 def render(self,p,yaw,extra=False):
  C=self.camera(yaw);xyz=C(p);hit,bar,dep=raster(xyz,self.F,C.size,one_sided=False);ok=hit>=0;owner=np.full(ok.shape,-1,int);owner[ok]=self.m.owner[hit[ok]]
  uv=np.einsum('ij,ijk->ik',bar[ok],self.m.uv[hit[ok]]);x=np.clip(np.floor(uv[:,0]*self.m.tex.shape[1]).astype(int),0,self.m.tex.shape[1]-1);y=np.clip(np.floor((1-uv[:,1])*self.m.tex.shape[0]).astype(int),0,self.m.tex.shape[0]-1)
  rgb=np.full((*ok.shape,3),240,np.uint8);rgb[ok]=self.m.tex[y,x]
  yy,xx=np.ogrid[:384,:384];a=np.sin(np.radians(yaw));cx=192-48*a;hw=115-45*abs(a);roi=(yy>=140)&(yy<285)&(xx>=cx-hw)&(xx<cx+hw)
  dark=(rgb[:,:,0]<235)&(rgb[:,:,1]<160)&(rgb[:,:,2]<165)&roi&ok
  teeth=(owner==31)&roi;tongue=(owner==5)&roi;aperture=dark|teeth|tongue
  masks={'outer':ok,'mouth_dark':dark,'visible_teeth':teeth,'visible_tongue':tongue,'visible_mouth_union':aperture}
  if extra:
   out=clay(p,self.F,hit,C);wire=visible_edges(xyz,self.F,dep,.0005)
   return {'masks':masks,'rgb':rgb,'depth':dep,'clay':out,'wire':wire}
  return {'masks':masks,'rgb':rgb}
