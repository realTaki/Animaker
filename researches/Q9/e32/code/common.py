"""Actual cuff strict projected source visibility and known-camera triangulation helpers."""
import numpy as np
S=512
TRAIN=[(270,0),(245,0),(295,0),(270,20),(270,-20),(245,15),(295,-15),(245,-17),(295,17)]
HELD=[(257.5,8),(282.5,-8),(232.5,12),(307.5,-12),(270,32),(270,-32)]
class RayScene:
 def __init__(self,cam,P,F):
  self.cam=cam;self.tri=cam(P)[F];self.lo=self.tri[:,:,:2].min(1);self.hi=self.tri[:,:,:2].max(1);self.a=self.tri[:,0,:2];self.u=self.tri[:,1,:2]-self.a;self.v=self.tri[:,2,:2]-self.a;self.det=self.u[:,0]*self.v[:,1]-self.u[:,1]*self.v[:,0]
 def hits(self,xy):
  ids=np.where((self.lo[:,0]<=xy[0]+1e-8)&(self.hi[:,0]>=xy[0]-1e-8)&(self.lo[:,1]<=xy[1]+1e-8)&(self.hi[:,1]>=xy[1]-1e-8)&(abs(self.det)>1e-12))[0]
  if not len(ids):return np.empty(0,int),np.empty(0,float)
  w=np.asarray(xy)-self.a[ids];u=self.u[ids];v=self.v[ids];de=self.det[ids];b=(w[:,0]*v[:,1]-w[:,1]*v[:,0])/de;c=(u[:,0]*w[:,1]-u[:,1]*w[:,0])/de;a=1-b-c;valid=(a>=-1e-9)&(b>=-1e-9)&(c>=-1e-9)
  ids=ids[valid];z=np.c_[a[valid],b[valid],c[valid]]
  if len(ids):return ids,np.einsum('ni,ni->n',z,self.tri[ids,:,2])
  return np.empty(0,int),np.empty(0,float)
def strict_pixel(cam,rays,faceowner,hit,point,eligible):
 pr=cam(point[None,:])[0];x,y,z=pr;ix=int(np.floor(x));iy=int(np.floor(y))
 if not(0<=ix<S and 0<=iy<S):return None
 ids,de=rays.hits(pr[:2])
 if not len(ids):return None
 near=float(de.max())
 if abs(near-z)>1e-7 or not np.any((abs(de-near)<=1e-7)&np.isin(faceowner[ids],eligible)):return None
 i=hit[iy,ix]
 if i<0 or faceowner[i] not in eligible:return None
 return [ix+.5,iy+.5]
def tri(cameras,obs):
 i=sorted(map(int,obs));o=np.asarray([obs[str(k)]for k in i]);cams=[cameras[k]for k in i]
 if len(i)<2:return {'qualified':False,'n':len(i)}
 A=np.vstack([c.axes[:2]for c in cams]);b=np.hstack([np.array([xy[0]-S/2,S/2-xy[1]])*c.span/S+c.target@c.axes[:2].T for c,xy in zip(cams,o)])
 rank=int(np.linalg.matrix_rank(A));cond=float(np.linalg.cond(A));p=np.linalg.lstsq(A,b,rcond=None)[0];pr=np.vstack([c(p[None,:])[0,:2]for c in cams]);rms=float(np.sqrt(np.mean((pr-o)**2)));angle=max(np.degrees(np.arccos(np.clip(a.axes[2]@b.axes[2],-1,1)))for j,a in enumerate(cams)for b in cams[j+1:])
 return {'qualified':bool(rank==3 and cond<=5 and rms<=1.5 and angle>=25),'n':len(i),'rank':rank,'condition':cond,'max_view_angle_deg':float(angle),'observed_reprojection_RMS_px':rms}
