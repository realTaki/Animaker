import numpy as np
from scipy.interpolate import BSpline
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.parent/'q3-rich-real-v1'))
from ribbon import transport,unit,shape_profile
M=8;TH=np.arange(M)*2*np.pi/M
def knots(K):return np.r_[np.zeros(4),np.linspace(0,1,K-2)[1:-1],np.ones(4)]
def basis(K,t):return BSpline.design_matrix(np.clip(t,0,1),knots(K),3).toarray()
def pack(cx,cz,w,r,h,c,p):
 return np.r_[cx,cz,w[:-1],r,h,c,p]
def unpack(x,K):
 assert len(x)==4*K+6
 return x[:K],x[K:2*K],np.r_[x[2*K:3*K-1],0.],x[3*K-1:4*K-1],x[4*K-1:4*K+2],x[4*K+2:4*K+5],x[-1]
def geometry(x,K,N,y0,y1,t=None,detail=False):
 t=np.linspace(0,1,N)if t is None else np.asarray(t);cx,cz,w,r,h,c,p=unpack(x,K);k=knots(K)
 sx=BSpline(k,cx,3);sz=BSpline(k,cz,3);sw=BSpline(k,w,3);sr=BSpline(k,r,3)
 center=np.c_[sx(t),y0+(y1-y0)*t,sz(t)];tangent=np.c_[sx.derivative()(t),np.full(len(t),y1-y0),sz.derivative()(t)];T=np.array([unit(q)for q in tangent])
 g=np.clip(t/.12,0,1);g=g*g*(3-2*g);eff=np.array([unit((1-v)*np.array([0.,-1.,0.])+v*u)for v,u in zip(g,T)])
 W,B=transport(eff);roll=sr(t);w0=W.copy();W=np.cos(roll)[:,None]*W+np.sin(roll)[:,None]*B;B=-np.sin(roll)[:,None]*w0+np.cos(roll)[:,None]*B
 width=sw(t);H=shape_profile(h,t);C=shape_profile(c,t);sin=np.sin(TH);front=np.maximum(sin,0)**p+np.minimum(sin,0);v=C[:-1,None]*sin[None,:]**2+H[:-1,None]*front[None,:]
 sec=width[:-1,None,None]*(np.cos(TH)[None,:,None]*W[:-1,None,:]+v[:,:,None]*B[:-1,None,:])
 P=np.concatenate([(center[:-1,None,:]+sec).reshape(-1,3),center[-1:]],axis=0);rings=len(t)-1;tip=rings*M;F=[]
 for i in range(rings-1):
  for j in range(M):
   a=i*M+j;b=i*M+(j+1)%M;c=(i+1)*M+j;d=(i+1)*M+(j+1)%M;F.extend([[a,b,d],[a,d,c]])
 for j in range(M):F.append([(rings-1)*M+j,(rings-1)*M+(j+1)%M,tip])
 F=np.asarray(F,np.int32)
 if not detail:return P,F
 acc=np.c_[sx.derivative(2)(t),np.zeros(len(t)),sz.derivative(2)(t)]
 curvature=np.linalg.norm(np.cross(tangent,acc),axis=1)/np.linalg.norm(tangent,axis=1)**3
 turn=np.degrees(np.arccos(np.clip((T[:-1]*T[1:]).sum(1),-1,1)))
 return P,F,dict(center=center,tangent=T,axisW=W,axisB=B,width=width,roll=roll,curvatureWidth=curvature*width,turn=turn,sectionH=H,sectionC=C)
def segments(P,F,h):
 T=P[F];Y=T[:,:,1];ix=np.where((Y.min(1)<h)&(Y.max(1)>=h))[0]
 if not len(ix):return np.empty((0,2,2))
 Y=Y[ix];t=T[ix];new=[]
 for a,b in [(0,1),(1,2),(2,0)]:
  cross=(Y[:,a]<h)&(Y[:,b]>=h)|(Y[:,b]<h)&(Y[:,a]>=h);ids=np.where(cross)[0];den=Y[ids,b]-Y[ids,a];q=t[ids,a]+((h-Y[ids,a])/den)[:,None]*(t[ids,b]-t[ids,a])
  if len(ids):new.extend(zip(ids,q[:,[0,2]]))
 if not new:return np.empty((0,2,2))
 idx=np.array([k for k,p in new]);pts=np.array([p for k,p in new]);order=np.argsort(idx,kind='stable');count=np.bincount(idx,minlength=len(ix));good=np.where(count[idx[order]]==2)[0]
 return pts[order][good].reshape(-1,2,2)
