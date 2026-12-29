import math
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import distance_transform_edt,binary_erosion
def score(a,b):
 u=a|b;i=a&b
 ea=a&~binary_erosion(a);eb=b&~binary_erosion(b)
 return {'IoU':float(i.sum()/u.sum()),'symmetric_contour_px':float((distance_transform_edt(~ea)[eb].mean()+distance_transform_edt(~eb)[ea].mean())/2)}
def sample(P,F,n,rng):
 tt=P[F];ar=np.linalg.norm(np.cross(tt[:,1]-tt[:,0],tt[:,2]-tt[:,0]),axis=1);ids=rng.choice(len(tt),n,p=ar/ar.sum());u=np.sqrt(rng.random(n));v=rng.random(n);w=np.c_[1-u,u*(1-v),u*v];return np.einsum('ni,nij->nj',w,tt[ids])
def pointtri(q,T):
 a,b,c=T.transpose(1,0,2);e=b-a;f=c-a;w=q-a;ee=np.einsum('ij,ij->i',e,e);ff=np.einsum('ij,ij->i',f,f);ef=np.einsum('ij,ij->i',e,f);we=np.einsum('ij,ij->i',w,e);wf=np.einsum('ij,ij->i',w,f);den=ee*ff-ef*ef;valid=den>1e-28
 u=np.divide(we*ff-wf*ef,den,out=np.zeros_like(den),where=valid);v=np.divide(wf*ee-we*ef,den,out=np.zeros_like(den),where=valid);inside=valid&(u>=0)&(v>=0)&(1-u-v>=0);r=w-u[:,None]*e-v[:,None]*f;dist=np.where(inside,np.einsum('ij,ij->i',r,r),np.inf)
 for x,y in [(a,b),(b,c),(c,a)]:
  h=y-x;z=q-x;norm=np.einsum('ij,ij->i',h,h);g=np.divide(np.einsum('ij,ij->i',z,h),norm,out=np.zeros_like(norm),where=norm>1e-28);z-=np.clip(g,0,1)[:,None]*h;dist=np.minimum(dist,np.einsum('ij,ij->i',z,z))
 return float(dist.min())
def nearest(q,P,F):
 t=P[F];c=t.mean(1);rad=float(np.linalg.norm(t-c[:,None,:],axis=2).max());tree=cKDTree(c);ij=tree.query(q,k=min(16,len(c)))[1];out=[]
 for x,ix in zip(q,ij):
  d=math.sqrt(pointtri(x,t[ix]));ids=tree.query_ball_point(x,d+rad+1e-12)
  assert ids;out.append(math.sqrt(pointtri(x,t[ids])))
 return np.array(out)
def surface(aP,aF,bP,bF,seed):
 rng=np.random.default_rng(seed);u=sample(aP,aF,900,rng);v=sample(bP,bF,900,rng);s=np.r_[nearest(u,bP,bF),nearest(v,aP,aF)]*1000
 return {'mean_mm':float(s.mean()),'RMS_mm':float(np.sqrt((s*s).mean())),'p95_mm':float(np.quantile(s,.95)),'max_mm':float(s.max()),'samples_per_direction':900}
