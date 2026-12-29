"""Shared observation-only light/camera registries and RGB conversion. No source arrays."""
import numpy as np
S=512
Y=np.array([.2126,.7152,.0722])
Q=[(15,0),(330,0)]
H=[(22.5,8),(337.5,-8),(67.5,12),(292.5,-12)]
unit=lambda x:x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-30)
LIGHT=unit(np.array([[0,0,1],[.8,0,1],[-.8,0,1],[0,.8,1],[0,-.8,1],[.65,.65,1],[-.65,-.65,1]],float))
CHECK=unit(np.array([[.45,-.65,1],[-.65,.30,1]],float))
def srgb2lin(x):
 x=np.asarray(x,float);return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
def lin2srgb(x):
 x=np.maximum(x,0);return np.where(x<=.0031308,12.92*x,1.055*x**(1/2.4)-.055)
def toRGB(x):return np.rint(np.clip(lin2srgb(x),0,1)*255).astype('u1')
def angle(a,b):return np.degrees(np.arccos(np.clip(np.sum(a*b,axis=-1),-1,1)))
