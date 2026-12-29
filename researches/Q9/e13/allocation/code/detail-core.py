import numpy as np, ctypes as C
from PIL import ImageFont
from pathlib import Path
D=Path(__file__).resolve().parent
def ptr(x):return C.c_void_p(x.ctypes.data)
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-30)
lib=C.CDLL(str(D/'raster.so'));lib.raster.argtypes=[C.c_int,*([C.c_void_p]*4),C.c_int,C.c_void_p,C.c_void_p,*([C.c_double]*4),*([C.c_void_p]*6)]
S=360;names=['PC-original-copy','PC-13000','PC-12126','Mobile-original-copy']
poses=[('Elbow_L_60',[.278,1.018,-.008],.45,45,30),('Knee_L_60',[.0559,.4144,.0151],.46,90,0),('Finger_L_curl',[.532,1.014,.004],.17,5,72)]
font=lambda n:ImageFont.load_default(size=n)
def draw(P,F,center,span,yaw,pitch):
 y,p=np.deg2rad([yaw,pitch]);z=np.array([np.sin(y)*np.cos(p),np.sin(p),np.cos(y)*np.cos(p)]);x=np.array([np.cos(y),0,-np.sin(y)]);B=np.stack([x,np.cross(z,x),z],axis=1);Q=(P-center)@B;Q[:,:2]*=S/span;Q[:,1]*=-1;Q[:,:2]+=S/2;Q=np.ascontiguousarray(Q)
 C0=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]);N=np.zeros_like(P)
 for j in range(3):np.add.at(N,F[:,j],C0)
 n=np.ascontiguousarray(unit(N)@B);fn=np.ascontiguousarray(unit(C0)@B);F=np.ascontiguousarray(F,dtype='i4');O=np.zeros(len(F),'i4');light=unit(np.array([-.4,.65,1.]));dep=np.full((S,S),-np.inf,'f8');ids=np.full((S,S),-1,'i4');face=ids.copy();ims=[np.full((S,S),245,'u1')for _ in range(3)]
 lib.raster(S,ptr(Q),ptr(n),ptr(fn),ptr(F),len(F),ptr(O),ptr(light),.38,.62,.65,.55,ptr(dep),ptr(ids),ptr(face),*[ptr(a)for a in ims]);return ims[0],ims[2]
