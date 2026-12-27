"""Editable independent cubic centerline and transported crescent ribbon."""
import numpy as np
from scipy.interpolate import BSpline
K=7;N=21;M=8;DEG=3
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
 x=np.asarray(x);assert len(x) in [29,34]
 base=(x[:K],x[K:2*K],np.r_[x[2*K:3*K-1],0.],x[3*K-1:4*K-1])
 if len(x)==29:return (*base,x[27:28],x[28:29],1.)
 return (*base,x[27:30],x[30:33],x[33])
def pack(cx,cz,w,r,thickness,camber,ridge=1.):
 h=np.atleast_1d(thickness);c=np.atleast_1d(camber);assert len(h)==len(c) and len(h) in [1,3]
 base=np.r_[cx,cz,w[:-1],r,h,c]
 return base if len(h)==1 else np.r_[base,ridge]
def shape_profile(ctrl,t):
 ctrl=np.asarray(ctrl);t=np.asarray(t)
 if len(ctrl)==1 or np.all(ctrl==ctrl[0]):return np.full(len(t),ctrl[0])
 return (1-t)**2*ctrl[0]+2*(1-t)*t*ctrl[1]+t*t*ctrl[2]
def geometry(x,y0,y1,ts=TS,details=False):
 cx,cz,w,roll,h,k,ridge=unpack(x);tt=np.asarray(ts)
 sx=BSpline(KNOT,cx,DEG);sz=BSpline(KNOT,cz,DEG);sw=BSpline(KNOT,w,DEG);sr=BSpline(KNOT,roll,DEG)
 P=np.c_[sx(tt),y0+(y1-y0)*tt,sz(tt)]
 tangent=np.c_[sx.derivative()(tt),np.full(len(tt),y1-y0),sz.derivative()(tt)]
 T=np.array([unit(q)for q in tangent]);g=np.clip(tt/.12,0,1);g=g*g*(3-2*g)
 T0=np.array([0.,-1.,0.]);eff=np.array([unit((1-v)*T0+v*t)for v,t in zip(g,T)])
 baseW,baseB=transport(eff);R=sr(tt);W=np.cos(R)[:,None]*baseW+np.sin(R)[:,None]*baseB;B=-np.sin(R)[:,None]*baseW+np.cos(R)[:,None]*baseB
 width=sw(tt);H=shape_profile(h,tt);C=shape_profile(k,tt)
 sin=np.sin(TH);front=np.maximum(sin,0.)**ridge+np.minimum(sin,0.)
 v=C[:-1,None]*sin[None,:]**2+H[:-1,None]*front[None,:]
 sec=width[:-1,None,None]*(np.cos(TH)[None,:,None]*W[:-1,None,:]+v[:,:,None]*B[:-1,None,:])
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
 return V,F,dict(center=P,tangent=T,effectiveT=eff,axisW=W,axisB=B,width=width,roll=R,curvature=curvature,turn=angle,curvatureWidth=curvature*width,sectionH=H,sectionC=C)
