from pathlib import Path
import hashlib,json,math
import numpy as np

SOURCE_SHA='8f8adb736ff2d46e373c7241f27f4df12b873afa2e5a4c1814de0ac9cbea245e'
COAT=['long coat tail R/0','long coat tail L/0'];HEM=['coat visible hem R1/0','coat visible hem L1/0'];SELECTED=COAT+HEM
OWN_HEM={tuple(sorted((a,b))) for a,b in zip(COAT,HEM)}
POSES=[('rest',0),('Willow_idle_turn_demo',1.),('Shared hand flex diagnostic',.6)]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def camera(obs,j,rect,Camera):
 x0,y0,x1,y1=rect;ax,gy,cy=obs['camera_anchors'][j];yaw=obs['camera_yaws'][j]
 ppm=(gy-cy)*1024/900/1.7;theta=math.radians(yaw);r=np.array([math.cos(theta),0,-math.sin(theta)])
 t=r*((.5*(x0+x1)-ax*1536/1350)/ppm);t[1]=(gy*1024/900-.5*(y0+y1))/ppm
 return Camera(t,(y1-y0)/ppm,yaw,size=(y1-y0,x1-x0)),ppm
def smooth(x):x=np.clip(x,0,1);return x*x*(3-2*x)
KNOTS=[.24,.43,.64,.83]
def basis(t):
 t=np.asarray(t,float);r=np.zeros((*t.shape,3),float)
 for k,(a,b) in enumerate(zip(KNOTS[:-1],KNOTS[1:])):
  m=(t>a)&(t<b);s=smooth((t-a)/(b-a))
  if k:r[...,k-1]+=np.where(m,1-s,0)
  r[...,k]+=np.where(m,s,0)
  r[...,k]+=np.isclose(t,b,rtol=0,atol=1e-12)
 r[...,2]+=t>KNOTS[-1]
 return r
def native_surfaces(M):
 return {name:(node,prim,p) for node,prim,name,p in M.surfaces()}
def arrays(M,p):
 return {k:M.array(v) for k,v in p['attributes'].items()}
def coat_chart(P,U):
 assert P.shape==(816,3)and U.shape==(816,2)
 uv=U[:408].reshape(24,17,2)
 assert np.allclose(uv[:,:,0],np.linspace(0,1,17)[None],atol=1e-7)and np.allclose(uv[:,:,1],np.linspace(0,1,24)[:,None],atol=1e-7)and np.array_equal(U[:408],U[408:])
 return P[:408].reshape(24,17,3),uv
def rail_projection(points,cam,rect,ys):
 q=cam(points[:408].reshape(24,17,3)[:,-1])[:,:2]+rect[:2]
 assert np.all(np.diff(q[:,1])>0) and ys.min()>=q[0,1] and ys.max()<=q[-1,1]
 return np.interp(ys,q[:,1],q[:,0]),q
