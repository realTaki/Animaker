"""Actual native surface binding and independent current-surface fit helpers."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix,eye,diags
from scipy.sparse.linalg import factorized
def unit(x):
 return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-15)
def frame(t):
 e=unit(t[:,1]-t[:,0]);n=unit(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]));u=np.cross(n,e)
 return np.stack((e,u,n),axis=-1)
def closest_many(P,F,Q,batch=128):
 """Exact nearest point in closed triangles; centroid-radius upper-bound pruning.
 Each triangle part (inside plane or closed edge) explicitly compared. Tie by triangle ID.
 """
 T=P[F];cen=T.mean(1);rad=np.linalg.norm(T-cen[:,None,:],axis=2).max(1)
 tree=cKDTree(cen);vt=cKDTree(P[np.unique(F)]);Ds=vt.query(Q)[0];out=[]
 for lo in range(0,len(Q),batch):
  x=Q[lo:lo+batch];dmax=Ds[lo:lo+len(x)];got=tree.query_ball_point(x,dmax+rad.max()+1e-12)
  g=np.repeat(np.arange(len(x)),list(map(len,got)));j=np.concatenate([np.asarray(k,int)for k in got])
  keep=np.linalg.norm(cen[j]-x[g],axis=1)<=dmax[g]+rad[j]+1e-12;g=g[keep];j=j[keep]
  q=x[g];a,b,c=np.moveaxis(T[j],1,0);e=b-a;f=c-a;v=q-a
  ee=(e*e).sum(1);ff=(f*f).sum(1);ef=(e*f).sum(1);ve=(v*e).sum(1);vf=(v*f).sum(1);det=ee*ff-ef*ef
  y=np.divide(ve*ff-vf*ef,det,out=np.zeros_like(det),where=det>1e-30);z=np.divide(vf*ee-ve*ef,det,out=np.zeros_like(det),where=det>1e-30)
  B=np.stack((1-y-z,y,z),axis=1);valid=(det>1e-30)&(B.min(1)>=0)
  H=np.einsum('ni,nij->nj',B,T[j]);s=((H-q)**2).sum(1);s[~valid]=np.inf
  for u,w in [(0,1),(1,2),(2,0)]:
   r=T[j,u];v=T[j,w]-r;vd=(v*v).sum(1);t=np.clip(np.divide(((q-r)*v).sum(1),vd,out=np.zeros_like(vd),where=vd>1e-30),0,1)
   h=r+t[:,None]*v;d=((h-q)**2).sum(1);take=d<s;H[take]=h[take];s[take]=d[take]
   cb=np.zeros((len(h),3));cb[:,u]=1-t;cb[:,w]=t;B[take]=cb[take]
  order=np.lexsort((j,s,g));chosen=order[np.r_[True,np.diff(g[order])!=0]]
  assert np.array_equal(g[chosen],np.arange(len(x))) and np.isfinite(s[chosen]).all()
  out.append((j[chosen],B[chosen],H[chosen],np.sqrt(s[chosen])))
 return tuple(np.concatenate([o[k]for o in out])for k in range(4))
def bind_rest(P,F,G):
 i,b,h,d=closest_many(P,F,G);A=frame(P[F[i]])
 offset=np.einsum('nji,nj->ni',A,G-h)
 return i,b,offset,d
def transfer(P,F,i,b,offset):
 t=P[F[i]];h=np.einsum('ni,nij->nj',b,t)
 return h+np.einsum('nij,nj->ni',frame(t),offset)
def boundary(F):
 e=np.vstack((F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]));E,c=np.unique(np.sort(e,axis=1),axis=0,return_counts=True)
 assert c.max()<=2
 return np.unique(E[c==1]),E[c==1]
def graph_lap(F,n):
 e=np.vstack((F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]));e=np.unique(np.sort(e,axis=1),axis=0);x,y=np.concatenate((e,e[:,::-1])).T
 A=coo_matrix((np.ones(len(x)),(x,y)),shape=(n,n)).tocsr();d=np.asarray(A.sum(1)).ravel();return eye(n,format='csr')-diags(1/np.maximum(d,1))@A
def independent_shape(P,F,G,GF,B,rest_gap,rest_dist,steps=6):
 """Per-shape current surface fit, same transported B initial and boundary.
 Preserve coarse style and anchor relative edges through Laplacian on change.
 Each iteration independently reprojects; robust gap term capped at 5 mm.
 """
 L=graph_lap(GF,len(G));fix,_=boundary(GF);free=np.setdiff1d(np.arange(len(G)),fix)
 # Objective ||X−B||² + 8||L(X−B)||² + 2||X−updated surface target||².
 LL=L.T@L;A=3*eye(len(G),format='csc')+8*LL
 solve=factorized(A[free][:,free].tocsc());X=B.copy();log=[]
 for k in range(steps):
  i,b,h,d=closest_many(P,F,X);n=frame(P[F[i]])[:,:,2]
  signed=((X-h)*n).sum(1);err=np.clip(rest_gap-signed,-.005,.005)
  target=X+n*err[:,None];rhs=2*(target-B)
  delta=np.zeros_like(X)
  for j in range(3):delta[free,j]=solve(rhs[free,j])
  X=B+delta;log.append({'step':k+1,'mean_abs_gap_error_mm':float(np.mean(np.abs(rest_gap-signed))*1000),'max_update_mm':float(np.max(np.linalg.norm(X-B,axis=1))*1000)})
 assert np.array_equal(X[fix],B[fix])
 return X,log
