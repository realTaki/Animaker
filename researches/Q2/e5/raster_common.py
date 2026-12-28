"""Q2/e5 fixed real-geometry calibrated raster. No source access."""
import math
import numpy as np
def camera(yaw,elevation,W=720):
 a,b=np.radians([yaw,elevation])
 right=np.array([np.cos(a),0.,-np.sin(a)])
 near=np.array([np.sin(a)*np.cos(b),np.sin(b),np.cos(a)*np.cos(b)])
 up=np.cross(near,right);R=np.stack([right,up,near])
 target=np.array([0.,1.4,0.]);scale=1350.*W/720
 A=scale*np.stack([right,-up]);off=np.full(2,W/2)-A@target
 return dict(yaw=yaw,elevation=elevation,W=W,target=target,scale=scale,R=R,A=A,off=off)
def project(P,c):
 return np.c_[P@c['A'].T+c['off'],(P-c['target'])@c['R'][2]]
def raster(P,F,c,N=None,colors=None,bary=False):
 """Nearest actual triangle, original front-face culling, pixel-center sampling.
 N [T,3,3] authored or geometric corner normals in anatomical world axes.
 """
 W=c['W'];Q=project(P,c);dep=np.full((W,W),-np.inf);tid=np.full((W,W),-1,np.int32)
 uv=np.zeros((W,W,2),np.float32) if bary else None
 rgb=np.full((W,W,3),[35,40,49],np.float32) if N is not None else None
 light=np.array([-.36,.75,.78]);light/=np.linalg.norm(light)
 if N is not None:
  assert colors is not None and len(N)==len(colors)==len(F)
 for i,idx in enumerate(F):
  a,b,d=Q[idx];den=(b[1]-d[1])*(a[0]-d[0])+(d[0]-b[0])*(a[1]-d[1])
  if den>=-1e-10:continue
  x0=max(0,math.floor(min(a[0],b[0],d[0])));x1=min(W-1,math.ceil(max(a[0],b[0],d[0])))
  y0=max(0,math.floor(min(a[1],b[1],d[1])));y1=min(W-1,math.ceil(max(a[1],b[1],d[1])))
  if x1<x0 or y1<y0:continue
  xx,yy=np.meshgrid(np.arange(x0,x1+1)+.5,np.arange(y0,y1+1)+.5)
  u=((b[1]-d[1])*(xx-d[0])+(d[0]-b[0])*(yy-d[1]))/den
  v=((d[1]-a[1])*(xx-d[0])+(a[0]-d[0])*(yy-d[1]))/den;w=1-u-v
  z=u*a[2]+v*b[2]+w*d[2];r=dep[y0:y1+1,x0:x1+1]
  hit=(u>=-1e-8)&(v>=-1e-8)&(w>=-1e-8)&(z>r)
  if not hit.any():continue
  r[hit]=z[hit];tid[y0:y1+1,x0:x1+1][hit]=i
  if bary:uv[y0:y1+1,x0:x1+1][hit]=np.stack([u[hit],v[hit]],axis=-1)
  if rgb is not None:
   n=u[...,None]*N[i,0]+v[...,None]*N[i,1]+w[...,None]*N[i,2]
   n/=np.maximum(np.linalg.norm(n,axis=-1)[...,None],1e-12)
   k=.50+.50*np.clip(n@light,0,1)
   rgb[y0:y1+1,x0:x1+1][hit]=k[hit,None]*colors[i]
 mask=tid>=0;assert np.array_equal(mask,np.isfinite(dep))
 return dict(mask=mask,depth=dep,tid=tid,bary=uv,rgb=None if rgb is None else np.uint8(rgb.clip(0,255)))
def geo_normals(P,F):
 n=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]])
 V=np.zeros_like(P)
 for k in range(3):np.add.at(V,F[:,k],n)
 V/=np.maximum(np.linalg.norm(V,axis=1)[:,None],1e-12)
 return V[F]
