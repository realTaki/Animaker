"""Small actual measured chart geometry operators for one local lid prototype."""
import numpy as np
def cross(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]
def bary(p,t):
 u=t[1]-t[0];v=t[2]-t[0];w=p-t[0];den=cross(u,v)
 if abs(den)<1e-10:return None
 b=cross(w,v)/den;c=cross(u,w)/den
 return np.array([1-b-c,b,c])
def intersect(A,B):
 """Convex triangle polygon in double; no sampled image approximation."""
 a=np.asarray(A,float);b=np.asarray(B,float)
 if abs(cross(a[1]-a[0],a[2]-a[0]))<1e-9 or abs(cross(b[1]-b[0],b[2]-b[0]))<1e-9:return []
 if cross(b[1]-b[0],b[2]-b[0])<0:b=b[::-1]
 polygon=list(a)
 for l,r in zip(b,np.roll(b,-1,axis=0)):
  if not polygon:return []
  out=[];edge=r-l
  prev=polygon[-1];pv=float(cross(edge,prev-l))
  for cur in polygon:
   cv=float(cross(edge,cur-l));pin=pv>=-1e-9;cin=cv>=-1e-9
   if pin!=cin:
    k=pv/(pv-cv);out.append(prev+k*(cur-prev))
   if cin:out.append(cur)
   prev,pv=cur,cv
  polygon=out
 if len(polygon)<3:return []
 q=np.asarray(polygon);ar=abs(float(np.sum(cross(q,np.roll(q,-1,axis=0)))))/2
 return q if ar>1e-8 else []
def depth_at(p,T):
 lo=T[:,:,:2].min(1);hi=T[:,:,:2].max(1);cand=np.flatnonzero(((lo<=p+1e-8)&(hi>=p-1e-8)).all(1))
 opts=[]
 for i in cand:
  b=bary(p,T[i,:,:2])
  if b is not None and b.min()>-1e-8:opts.append((float(b.min()),i,b))
 if not opts:raise ValueError('No actual original optic triangle supports target chart point')
 _,k,b=max(opts,key=lambda q:q[0]);return float(b@T[k,:,2])
