"""Editable independent cubic centerline and transported crescent ribbon."""
import numpy as np
from scipy.interpolate import BSpline
K=7;N=41;M=12;DEG=3
KNOT=np.r_[np.zeros(DEG+1),np.linspace(0,1,K-DEG+1)[1:-1],np.ones(DEG+1)]
assert len(KNOT)==K+DEG+1
TS=np.linspace(0,1,N);SECT=TS[:-1]
TH=np.arange(M)*2*np.pi/M
def basis(t):
 return BSpline.design_matrix(np.asarray(t),KNOT,DEG).toarray()
def unit(v):
 n=np.linalg.norm(v)
 if n<1e-12 or not np.isfinite(n):raise ValueError('invalid frame')
 return v/n
def transport(T):
 T=np.array([unit(t)for t in T])
 W=[];a=np.array([1.,0,0]);a-=T[0]*(a@T[0])
 if np.linalg.norm(a)<1e-8:
  a=np.array([0.,0,1.]);a-=T[0]*(a@T[0])
 W.append(unit(a))
 for i in range(1,len(T)):
  u,v=T[i-1],T[i];c=np.clip(u@v,-1,1);cross=np.cross(u,v);s=np.linalg.norm(cross);p=W[-1]
  if s>1e-10:
   axis=cross/s;p=c*p+s*np.cross(axis,p)+(1-c)*axis*(axis@p)
  elif c<0:raise ValueError('transport reversal')
  p-=v*(p@v);W.append(unit(p))
 W=np.array(W);B=np.cross(T,W)
 return W,B
def unpack(x):
 x=np.asarray(x);assert len(x)==4*K+1
 return x[:K],x[K:2*K],np.r_[x[2*K:3*K-1],0.],x[3*K-1:4*K-1],x[-2],x[-1]
def pack(cx,cz,w,r,thickness,camber):
 return np.r_[cx,cz,w[:-1],r,thickness,camber]
def geometry(x,y0,y1,ts=TS,details=False):
 cx,cz,w,roll,h,k=unpack(x);tt=np.asarray(ts)
 sx=BSpline(KNOT,cx,DEG);sz=BSpline(KNOT,cz,DEG);sw=BSpline(KNOT,w,DEG);sr=BSpline(KNOT,roll,DEG)
 P=np.c_[sx(tt),y0+(y1-y0)*tt,sz(tt)]
 tangent=np.c_[sx.derivative()(tt),np.full(len(tt),y1-y0),sz.derivative()(tt)]
 T=np.array([unit(q)for q in tangent]);g=np.clip(tt/.12,0,1);g=g*g*(3-2*g)
 T0=np.array([0.,-1.,0.]);eff=np.array([unit((1-v)*T0+v*t)for v,t in zip(g,T)])
 baseW,baseB=transport(eff);R=sr(tt);W=np.cos(R)[:,None]*baseW+np.sin(R)[:,None]*baseB;B=-np.sin(R)[:,None]*baseW+np.cos(R)[:,None]*baseB
 width=sw(tt);sec=width[:-1,None,None]*(np.cos(TH)[None,:,None]*W[:-1,None,:]+(k*np.sin(TH)**2+h*np.sin(TH))[None,:,None]*B[:-1,None,:])
 V=np.concatenate([(P[:-1,None,:]+sec).reshape(-1,3),P[-1:]],axis=0);rings=len(tt)-1;tip=rings*M
 G=[]
 for i in range(rings-1):
  for j in range(M):
   a=i*M+j;b=i*M+(j+1)%M;c=(i+1)*M+j;d=(i+1)*M+(j+1)%M
   G.extend([[a,b,d],[a,d,c]])
 for j in range(M):G.append([(rings-1)*M+j,(rings-1)*M+(j+1)%M,tip])
 F=np.asarray(G,np.int32)
 # N = eff direction down, W×B = eff. Side outward check; orientation by source-independent signed radial.
 # At theta=0, around-direction B and path tangent T; B×T = W, as desired.
 if not details:return V,F
 acc=np.c_[sx.derivative(2)(tt),np.zeros(len(tt)),sz.derivative(2)(tt)]
 curvature=np.linalg.norm(np.cross(tangent,acc),axis=1)/np.linalg.norm(tangent,axis=1)**3
 angle=np.degrees(np.arccos(np.clip(np.sum(T[:-1]*T[1:],axis=1),-1,1)))
 return V,F,dict(center=P,tangent=T,effectiveT=eff,axisW=W,axisB=B,width=width,roll=R,curvature=curvature,turn=angle,curvatureWidth=curvature*width)
