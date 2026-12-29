"""Actual known licensed original Akane source geometry and ordinary unlit RGB source texture.
Target source cameras and author target identities are never read here.
"""
from pathlib import Path
import sys,hashlib,json,io,zipfile,numpy as np,cv2
from PIL import Image
D=Path(__file__).resolve().parent
R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}')
sys.path.insert(0,'${ANIMAKE_HISTORICAL_E20_STUDY}')
from model import Model
from base.qa.render_views import Camera,raster,clay,visible_edges
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
KEYS=['ears_Large','ears_long'];SIZE=(480,480);SPAN=.305;RED_ROWS=(242,313)
class EarModel:
    def __init__(self):
        self.orig=Model();self.P=self.orig.P;self.F=self.orig.F;self.uv=self.orig.uv;self.owner=self.orig.owner;self.target=self.orig.target.copy()
        self.D={n:self.orig.G['shapes'][n]for n in KEYS}
        self.earV=np.unique(np.concatenate([self.orig.cc[i]['rawVIndices']for i in [2,3]]));self.skinV=self.orig.cc[0]['rawVIndices'];self.earF=[self.orig.allF[self.orig.componentTI[i]]for i in [2,3]];self.skinF=self.orig.allF[self.orig.componentTI[0]]
        assert self.orig.rawSHA=='6dc8bfd74835e482f625a6a27843d2780a898153fef5a0a51de060bfe476e926'
        assert self.orig.textureSHA=='7a1a93b649d068a484737fad499f6cfb496a502bd2498d582cee916094f1fe7b'
        with zipfile.ZipFile('${ANIMAKE_CC0_SOURCE_ROOT}/private/akane_ver1.0.zip')as z:
            texraw=z.read(next(n for n in z.namelist()if n.endswith('/TEX/EX3_Body1.png')))
        assert hashlib.sha256(texraw).hexdigest()==self.orig.textureSHA
        self.alpha=np.asarray(Image.open(io.BytesIO(texraw)).convert('RGBA'))[:,:,3]
        assert all(not np.any(self.D[k][np.setdiff1d(np.arange(len(self.P)),self.earV)])for k in KEYS)
    def camera(self,y):return Camera(self.target,SPAN,y,0,SIZE)
    def points(self,k,w):
        assert (k is None and w==0)or(k in self.D and 0<=w<=1)
        return self.P if k is None else self.P+float(w)*self.D[k]
    def render(self,p,y,extra=False):
        c=self.camera(y);q=c(p);hit,bary,dep=raster(q,self.F,c.size,one_sided=False);ok=hit>=0
        uv=np.einsum('ij,ijk->ik',bary[ok],self.uv[hit[ok]])
        tex=self.orig.tex;x=np.clip(np.floor(uv[:,0]*tex.shape[1]).astype(int),0,tex.shape[1]-1);yy=np.clip(np.floor((1-uv[:,1])*tex.shape[0]).astype(int),0,tex.shape[0]-1)
        rgb=np.full((*ok.shape,3),240,np.uint8);rgb[ok]=tex[yy,x,:3]
        if not extra:return rgb
        owner=np.full(ok.shape,-1,int);owner[ok]=self.owner[hit[ok]]
        return {'rgb':rgb,'dep':dep,'ear':np.isin(owner,[2,3]),'head':ok,'clay':clay(p,self.F,hit,c),'wire':visible_edges(q,self.F,dep,.0004),'winnerAlphaUnder128':int((self.alpha[yy,x]<128).sum())}
def observed_masks(rgb):
    """RGB-only shape and stable optical red pigment (including lash pixels).
    Known original unlit material, fixed image scale/center/pitch; not arbitrary segmentation.
    """
    a=np.asarray(rgb)
    if a.dtype!=np.uint8 or a.shape!=(*SIZE,3):raise ValueError('expected actual fixed gauge RGB uint8')
    x=a.astype(np.int16);h=np.any(x!=240,axis=2);yy=np.arange(SIZE[0])[:,None];p=(x[:,:,0]>=120)&(x[:,:,0]-x[:,:,1]>=80)&(x[:,:,0]-x[:,:,2]>=80)&(yy>=RED_ROWS[0])&(yy<RED_ROWS[1])
    return {'contour':h,'stableOpticalPigment':p}
def iou(a,b):
    u=(a|b).sum();return float((a&b).sum()/u)if u else 0.
