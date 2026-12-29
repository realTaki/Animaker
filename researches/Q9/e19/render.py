"""Actual orthographic native geometry raster, common mask/flat/wire and owner depth."""
import ctypes as C,subprocess
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
def unit(v):return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-30)
def basis(yaw,pitch):
 y,p=np.deg2rad([yaw,pitch]);z=np.array([np.sin(y)*np.cos(p),np.sin(p),np.cos(y)*np.cos(p)]);x=np.array([np.cos(y),0.,-np.sin(y)]);return np.stack([x,np.cross(z,x),z],axis=1)
def ptr(x):return C.c_void_p(x.ctypes.data)
def lib():
 p=D/'raster.so'
 if not p.exists():subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(D/'raster.cpp'),'-o',str(p)],check=True)
 x=C.CDLL(str(p));x.raster.argtypes=[C.c_int,*([C.c_void_p]*4),C.c_int,C.c_void_p,C.c_void_p,*([C.c_double]*4),*([C.c_void_p]*6)];return x
def project(P,yaw,pitch,span,S):
 B=basis(yaw,pitch);X=P@B;X[:,:2]*=S/span;X[:,1]*=-1;X[:,:2]+=S/2;return np.ascontiguousarray(X),B
def render(P,F,yaw,pitch,span,S,owner=None):
 X,B=project(P,yaw,pitch,span,S);F=np.ascontiguousarray(F,'i4');cr=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]);N=np.zeros_like(P)
 for i in range(3):np.add.at(N,F[:,i],cr)
 nn=np.ascontiguousarray(unit(N)@B);fn=np.ascontiguousarray(unit(cr)@B);light=unit(np.array([-.4,.65,1.]));dep=np.full((S,S),-np.inf);ids=np.full((S,S),-1,'i4');face=ids.copy();O=np.ascontiguousarray(np.ones(len(F),'i4') if owner is None else owner,'i4');im=[np.full((S,S),245,'u1')for _ in range(3)];lib().raster(S,ptr(X),ptr(nn),ptr(fn),ptr(F),len(F),ptr(O),ptr(light),.38,.62,.62,.57,ptr(dep),ptr(ids),ptr(face),*[ptr(a)for a in im])
 return ids>=0,im[0],im[2],ids,dep,face
