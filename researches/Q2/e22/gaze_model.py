"""Actual original Akane optical native shape basis and ordinary RGB cue.
No private target author state, target XYZ, or target part masks.
"""
from pathlib import Path
import sys,io,zipfile,json,hashlib,numpy as np,cv2
from PIL import Image
D=Path(__file__).resolve().parent
sys.path.insert(0,'${ANIMAKE_HISTORICAL_E20_STUDY}')
from model import Model
from base.qa.render_views import raster,clay,visible_edges
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
KEYS=['PUPIL_right','PUPIL_left','PUPIL_top','PUPIL_under']
TRAIN=[-58,58,75];HELD=[-75,-35,0,35,85]
def cue(rgb):
    a=np.asarray(rgb)
    if a.shape!=(384,384,3)or a.dtype!=np.uint8:raise ValueError('actual calibrated source RGB required')
    q=a.astype(np.int16);yy=np.arange(len(a))[:,None]
    return (q[:,:,0]>=150)&(q[:,:,0]-q[:,:,1]>=70)&(q[:,:,0]-q[:,:,2]>=90)&(yy>=197)&(yy<265)
def stat(q,min_px=20):
    y,x=np.nonzero(q);return {'actualPixels':len(y),'centroidXY':[float(x.mean()),float(y.mean())]if len(y)>=min_px else None}
class Gaze:
    def __init__(self):
        self.orig=Model();self.P=self.orig.P;self.F=self.orig.F;self.owner=self.orig.owner;self.uv=self.orig.uv
        self.D={k:self.orig.G['shapes'][k]for k in KEYS}
        self.eyeIDs=[[13,17],[14,18]];self.eyeV=[np.unique(np.concatenate([self.orig.cc[i]['rawVIndices']for i in j]))for j in self.eyeIDs]
        self.visibleOpticalV=np.unique(np.concatenate(self.eyeV));self.eyeF=[self.orig.allF[np.concatenate([self.orig.componentTI[i]for i in j])]for j in self.eyeIDs]
        self.hostF=self.orig.allF[np.concatenate([self.orig.componentTI[i]for i in [0,8,9]])]
        self.nativeSupport=np.unique(np.concatenate([np.flatnonzero(np.linalg.norm(z,axis=1)>1e-7)for z in self.D.values()]))
        assert self.orig.rawSHA=='6dc8bfd74835e482f625a6a27843d2780a898153fef5a0a51de060bfe476e926'and self.orig.textureSHA=='7a1a93b649d068a484737fad499f6cfb496a502bd2498d582cee916094f1fe7b'
        assert all(not np.any(z[self.orig.cc[0]['rawVIndices']])for z in self.D.values())
        with zipfile.ZipFile('${ANIMAKE_CC0_SOURCE_ROOT}/private/akane_ver1.0.zip')as z:raw=z.read(next(n for n in z.namelist()if n.endswith('/TEX/EX3_Body1.png')))
        assert hashlib.sha256(raw).hexdigest()==self.orig.textureSHA
        self.alpha=np.asarray(Image.open(io.BytesIO(raw)).convert('RGBA'))[:,:,3]
    def points(self,k,w):
        assert (k is None and w==0)or(k in self.D and 0<=w<=1)
        return self.P if k is None else self.P+float(w)*self.D[k]
    def render(self,p,y,side=None,extra=False):
        # A: physical isolated same near-eye optics only. B: actual whole head visibility.
        # All image observations use same exact original source unlit atlas and true calibrated camera.
        if side is None:F,uv,owner=self.F,self.uv,self.owner
        else:
            idx=np.isin(self.owner,self.eyeIDs[0 if side>0 else 1]);F,uv,owner=self.F[idx],self.uv[idx],self.owner[idx]
        c=self.orig.camera(y);q=c(p);hit,bc,dep=raster(q,F,c.size,one_sided=False);ok=hit>=0
        u=np.einsum('ij,ijk->ik',bc[ok],uv[hit[ok]]);x=np.clip(np.floor(u[:,0]*self.orig.tex.shape[1]).astype(int),0,self.orig.tex.shape[1]-1);yy=np.clip(np.floor((1-u[:,1])*self.orig.tex.shape[0]).astype(int),0,self.orig.tex.shape[0]-1)
        rgb=np.full((*ok.shape,3),240,np.uint8);rgb[ok]=self.orig.tex[yy,x,:3]
        if not extra:return rgb
        own=np.full(ok.shape,-1,int);own[ok]=owner[hit[ok]]
        return {'rgb':rgb,'dep':dep,'head':ok,'owner':own,'visibleOptics':np.isin(own,[13,14,17,18]),'winnerAlphaUnder128':int((self.alpha[yy,x]<128).sum()),'clay':clay(p,F,hit,c),'wire':visible_edges(q,F,dep,.0004)}
def roi_for(row):
    x=np.arange(384)[None,:];return x>=row['sourceNeutralProjectedMidX'] if row['fixedRoiPositiveX'] else x<row['sourceNeutralProjectedMidX']
def obs_xy(rgb,roi):
    return stat(cue(rgb)&roi,20)
