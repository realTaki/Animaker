"""Generic real-mesh image observation and visible candidate projections, no source file IO."""
import numpy as np
SIZE=560;SC=1000.;TRAIN=[(5,0),(25,0),(55,0),(85,0),(115,0),(145,0),(175,0)]
HELD=[(-18,16),(39,-24),(99,22),(142,-16),(167,11),(-128,-19)]
L0=np.array([[0,0,1],[.8,0,1],[-.8,0,1],[0,.8,1],[0,-.8,1],[.65,.65,1],[.65,-.65,1],[-.65,.65,1],[-.65,-.65,1]],float)
LIGHT=L0/np.linalg.norm(L0,axis=1)[:,None];AMB=.1;DIFF=.85
def camera(yaw,pitch):
 a,b=np.deg2rad([yaw,pitch]);r=np.array([np.cos(a),0,-np.sin(a)]);f=np.array([np.sin(a)*np.cos(b),np.sin(b),np.cos(a)*np.cos(b)]);u=np.cross(f,r);return np.stack([r,u,f])
def normals(P,F):
 t=P[F];n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);q=np.zeros_like(P)
 for i in range(3):np.add.at(q,F[:,i],n)
 return q/np.maximum(np.linalg.norm(q,axis=1)[:,None],1e-15)
def render(P,F,cam):
 q=P@cam.T;uv=q[:,:2]*[SC,-SC]+SIZE/2;z=np.full((SIZE,SIZE),-np.inf);N=np.zeros((SIZE,SIZE,3));vn=normals(P,F)@cam.T
 for f in F:
  p=uv[f];lo=np.maximum(np.floor(p.min(0)).astype(int),0);hi=np.minimum(np.ceil(p.max(0)).astype(int),SIZE-1)
  if np.any(lo>hi):continue
  x0,y0=lo;x1,y1=hi;X,Y=np.meshgrid(np.arange(x0,x1+1)+.5,np.arange(y0,y1+1)+.5);u=p[1]-p[0];v=p[2]-p[0];det=u[0]*v[1]-u[1]*v[0]
  if abs(det)<1e-12:continue
  dx,dy=X-p[0,0],Y-p[0,1];b=(dx*v[1]-dy*v[0])/det;c=(u[0]*dy-u[1]*dx)/det;a=1-b-c;depth=a*q[f[0],2]+b*q[f[1],2]+c*q[f[2],2];zz=z[y0:y1+1,x0:x1+1];m=(a>=-1e-9)&(b>=-1e-9)&(c>=-1e-9)&(depth>zz)
  nn=a[:,:,None]*vn[f[0]]+b[:,:,None]*vn[f[1]]+c[:,:,None]*vn[f[2]]
  nn/=np.maximum(np.linalg.norm(nn,axis=-1)[:,:,None],1e-15);nn=np.where(nn[:,:,2:]<0,-nn,nn);zz[m]=depth[m];N[y0:y1+1,x0:x1+1][m]=nn[m]
 return np.isfinite(z),z,N
def intensity(mask,N,light):
 out=np.full((SIZE,SIZE),240,np.uint8)
 out[mask]=np.round(np.clip(AMB+DIFF*np.maximum(N[mask]@light,0.),0,1)*255).astype(np.uint8)
 return out
def color(mask,N,light=np.array([-.45,.65,.85]),base=(166,147,204)):
 light=np.asarray(light,float);light/=np.linalg.norm(light);out=np.full((SIZE,SIZE,3),[242,240,238],np.uint8)
 v=.42+.58*np.maximum(N[mask]@light,0)
 out[mask]=np.round(v[:,None]*np.asarray(base)[None,:]).astype(np.uint8)
 return out
def visible_points(P,F,cam,xy,vertexN=None):
 """Exact candidate visible surface at supplied observed pixel centres. No source geometry."""
 q=P@cam.T;uv=q[:,:2]*[SC,-SC]+SIZE/2;t=uv[F];p0=t[:,0];u=t[:,1]-p0;v=t[:,2]-p0;det=u[:,0]*v[:,1]-u[:,1]*v[:,0]
 valid_det=np.abs(det)>1e-10;safe=np.where(valid_det,det,1.)
 dx=xy[:,0,None]-p0[None,:,0];dy=xy[:,1,None]-p0[None,:,1]
 b=(dx*v[None,:,1]-dy*v[None,:,0])/safe;c=(u[None,:,0]*dy-u[None,:,1]*dx)/safe;a=1-b-c
 faceDepth=q[F,2];z=a*faceDepth[:,0]+b*faceDepth[:,1]+c*faceDepth[:,2];valid=valid_det[None,:]&(a>=-1e-9)&(b>=-1e-9)&(c>=-1e-9)
 zz=np.where(valid,z,-np.inf);idx=zz.argmax(1);r=np.arange(len(xy));seen=np.isfinite(zz[r,idx]);vn=normals(P,F) if vertexN is None else vertexN;N=vn@cam.T;faces=F[idx];w=np.c_[a[r,idx],b[r,idx],c[r,idx]]
 nn=(w[:,:,None]*N[faces]).sum(1);nn/=np.maximum(np.linalg.norm(nn,axis=1)[:,None],1e-15);nn=np.where(nn[:,2:]<0,-nn,nn);return seen,nn
