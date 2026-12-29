"""Known-camera continuous orthographic ray/triangle and marker triangulation helpers."""
import numpy as np
S=512
TRAIN=[(y,30)for y in range(0,360,45)]+[(y,55)for y in range(0,360,90)]
HELD=[(22.5,38),(112.5,42),(202.5,38),(292.5,42),(67.5,48),(247.5,49)]
class RayScene:
 def __init__(self,cam,P,F):
  self.cam=cam;self.tri=cam(P)[F];self.lo=self.tri[:,:,:2].min(1);self.hi=self.tri[:,:,:2].max(1);self.a=self.tri[:,0,:2];self.u=self.tri[:,1,:2]-self.a;self.v=self.tri[:,2,:2]-self.a;self.det=self.u[:,0]*self.v[:,1]-self.u[:,1]*self.v[:,0]
 def hits(self,xy):
  ids=np.where((self.lo[:,0]<=xy[0]+1e-8)&(self.hi[:,0]>=xy[0]-1e-8)&(self.lo[:,1]<=xy[1]+1e-8)&(self.hi[:,1]>=xy[1]-1e-8)&(abs(self.det)>1e-12))[0]
  if not len(ids):return np.empty(0,int),np.empty(0,float)
  w=np.asarray(xy)-self.a[ids];u=self.u[ids];v=self.v[ids];de=self.det[ids];b=(w[:,0]*v[:,1]-w[:,1]*v[:,0])/de;c=(u[:,0]*w[:,1]-u[:,1]*w[:,0])/de;a=1-b-c;valid=(a>=-1e-9)&(b>=-1e-9)&(c>=-1e-9)
  ids=ids[valid];z=np.c_[a[valid],b[valid],c[valid]]
  if len(ids):dep=np.einsum('ni,ni->n',z,self.tri[ids,:,2]);return ids,dep
  return np.empty(0,int),np.empty(0,float)
 def nearest(self,xy,face_owner):
  i,z=self.hits(xy)
  if not len(i):return None
  j=int(np.argmax(z));c=self.cam;local=np.array([(xy[0]-S/2)*c.span/S,(S/2-xy[1])*c.span/S,z[j]])
  p=c.target+local@c.axes
  return p,int(face_owner[i[j]]),int(i[j])
def strict_pixel(cam,rays,faceowner,hit,point,owner):
 pr=cam(point[None,:])[0];x,y,z=pr;ix=int(np.floor(x));iy=int(np.floor(y))
 if not (0<=ix<S and 0<=iy<S):return None
 ids,de=rays.hits(pr[:2])
 if not len(ids):return None
 near=float(de.max())
 # Strict true source visibility: only actual exact ray at marker, no foreground depth tolerated beyond numerical epsilon.
 if abs(near-z)>1e-7 or not np.any((np.abs(de-near)<=1e-7)&(faceowner[ids]==owner)):return None
 fi=hit[iy,ix]
 if fi<0 or faceowner[fi]!=owner:return None
 return [ix+.5,iy+.5]
def tri_observed(cameras,observed):
 i=sorted(map(int,observed));o=np.asarray([observed[str(j)]for j in i]);cams=[cameras[j]for j in i]
 if len(i)<2:return {'qualified':False,'n':len(i)}
 A=np.vstack([c.axes[:2]for c in cams]);v=np.hstack([np.array([xy[0]-S/2,S/2-xy[1]])*c.span/S+c.target@c.axes[:2].T for c,xy in zip(cams,o)])
 rank=int(np.linalg.matrix_rank(A));cond=float(np.linalg.cond(A));q=np.linalg.lstsq(A,v,rcond=None)[0];pr=np.vstack([c(q[None,:])[0,:2]for c in cams]);rms=float(np.sqrt(np.mean((pr-o)**2)));an=max(float(np.degrees(np.arccos(np.clip(c.axes[2]@b.axes[2],-1,1))))for j,c in enumerate(cams)for b in cams[j+1:])
 return {'qualified':bool(rank==3 and cond<=4 and rms<=1.5 and an>=35),'n':len(i),'rank':rank,'condition':cond,'max_view_angle_deg':an,'observed_reprojection_RMS_px':rms,'position':q}
