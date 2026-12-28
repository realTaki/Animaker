"""Generic body fixture support; no native source data access."""
from pathlib import Path
import hashlib,json,ctypes,math
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
C=json.loads((ROOT/'config.json').read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def _jsonscalar(x):
 if isinstance(x,np.generic):return x.item()
 raise TypeError(type(x).__name__)
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False,default=_jsonscalar)+'\n')
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-30)
def norms(P,F):
 t=P[F];return unit(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]))
def vnorm(P,F):
 t=P[F];n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);v=np.zeros_like(P,dtype=float)
 for d in range(3):np.add.at(v,F[:,d],n)
 return unit(v)
def cam(view,S):
 a,b=np.deg2rad(view);r=np.array([np.cos(a),0.,-np.sin(a)]);v=np.array([np.sin(a)*np.cos(b),np.sin(b),np.cos(a)*np.cos(b)]);u=np.cross(v,r)
 return np.stack([r,u,v]),S/C['ortho_width_mm']
def project(P,view,S):
 R,k=cam(view,S);Q=P@R.T;Q[:,:2]*=k;Q[:,1]*=-1;Q[:,:2]+=S/2;return Q
class Raster:
 def __init__(self,lib):
  self.lib=ctypes.CDLL(str(Path(lib).resolve()));self.fn=self.lib.raster
  self.fn.argtypes=[ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*6;self.fn.restype=None
 def __call__(self,P,F,view,S):
  R,k=cam(view,S);Q=np.ascontiguousarray(project(P,view,S),dtype=np.float64);F=np.ascontiguousarray(F,dtype=np.int32);N=np.ascontiguousarray(norms(P,F)@R.T,dtype=np.float64)
  depth=np.full((S,S),-np.inf);ids=np.full((S,S),-1,np.int32);normal=np.zeros((S,S,3))
  self.fn(len(F),S,*[ctypes.c_void_p(x.ctypes.data) for x in (Q,F,N,depth,ids,normal)])
  return ids>=0,depth,normal,ids
def coords(frame,world):
 O=np.asarray(frame['origin_canonical_m']);Q=np.asarray(world,dtype=float).copy();Q[..., [0,2]]*=-1;return (Q-O)*1000
def point_to_segment(P,a,b):
 d=b-a;t=np.clip(((P-a)@d)/max(d@d,1e-30),0,1);q=a+t[:,None]*d
 return np.linalg.norm(P-q,axis=1)
def region_ids(P,anchors):
 A=np.stack([anchors[k] for k in C['region_anchor_names']]);D=np.linalg.norm(P[:,None]-A[None],axis=2)/np.array(C['region_radii_mm'])
 i=D.argmin(1);return np.where(D[np.arange(len(P)),i]<=1,i,-1)
def skin_points(P,J,W,M):
 # P is centered metric mm, M in this same frame; J refers candidate generic semantic joint indices.
 return np.einsum('vjab,vb,vj->va',M[J],np.c_[P,np.ones(len(P))],W)[:,:3]
def visual(r,P,F,view,S,wire=False):
 from PIL import Image
 fn=r.lib.visual;fn.argtypes=[ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*7;fn.restype=None
 R,_=cam(view,S);p=np.ascontiguousarray(project(P,view,S),dtype=float);f=np.ascontiguousarray(F,dtype=np.int32);n=np.ascontiguousarray(vnorm(P,F)@R.T,dtype=float)
 depth=np.full((S,S),-np.inf);idx=np.full((S,S),-1,np.int32);nn=np.zeros((S,S,3));edge=np.zeros((S,S),np.uint8)
 fn(len(f),S,*[ctypes.c_void_p(x.ctypes.data)for x in (p,f,n,depth,idx,nn,edge)])
 L=unit(np.array([-.35,.5,1.]));s=.39+.61*np.clip(unit(nn)@L,0.,1.);rgb=np.full((S,S,3),[30,37,46],np.uint8);fg=idx>=0
 rgb[fg]=np.round(s[fg,None]*np.array([218,209,199])).astype(np.uint8)
 if wire:rgb[(edge>0)&fg]=[62,76,90]
 return Image.fromarray(rgb)
