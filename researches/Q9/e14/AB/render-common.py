import ctypes as C,subprocess
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
S=512;span=.19;center=np.array([.003,0.,0.]);train=[0,45,90,135];held=[[25,0],[70,0],[115,0],[160,0],[45,22]];cuts=[-.075,.082]
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-30)
def project(P,theta,tilt=0):
 a=np.deg2rad(theta);b=np.deg2rad(tilt);near=np.array([np.sin(b),np.cos(a)*np.cos(b),np.sin(a)*np.cos(b)]);right=unit(np.array([1.,0,0])-near*near[0]);up=np.cross(near,right);B=np.stack([right,up,near],axis=1);x=(P-center)@B;x[:,:2]*=S/span;x[:,1]*=-1;x[:,:2]+=S/2;return np.ascontiguousarray(x),B
def ptr(x):return C.c_void_p(x.ctypes.data)
def lib():
 p=D/'raster.so'
 if not p.exists():subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(D/'raster.cpp'),'-o',str(p)],check=True)
 x=C.CDLL(str(p));x.raster.argtypes=[C.c_int,*([C.c_void_p]*4),C.c_int,C.c_void_p,C.c_void_p,*([C.c_double]*4),*([C.c_void_p]*6)];return x
def render(P,F,theta,tilt=0):
 X,B=project(P,theta,tilt);F=np.ascontiguousarray(F,'i4');cross=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]);n=np.zeros_like(P)
 for j in range(3):np.add.at(n,F[:,j],cross)
 n=np.ascontiguousarray(unit(n)@B);fn=np.ascontiguousarray(unit(cross)@B);L=unit(np.array([-.4,.65,1.]));dep=np.full((S,S),-np.inf);ids=np.full((S,S),-1,'i4');face=ids.copy();owner=np.zeros(len(F),'i4');im=[np.full((S,S),245,'u1')for _ in range(3)];lib().raster(S,ptr(X),ptr(n),ptr(fn),ptr(F),len(F),ptr(owner),ptr(L),.38,.62,.62,.55,ptr(dep),ptr(ids),ptr(face),*[ptr(x)for x in im])
 return ids>=0,im[0],im[2]
