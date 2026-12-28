"""Fit one rest-space scalar material across all calibrated observations.
Input: physical points, signed target values, bounds, voxel counts.
No view, pose or private dataset is assumed; callers pre-register training frames.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve, lsqr
def fit_field(X,Y,bounds,shape,smooth=1.7,ridge=.42,weights=None):
    X=np.asarray(X,float);Y=np.asarray(Y,float);s0,s1=np.asarray(bounds,float);N=np.asarray(shape,int)
    if X.shape!=(len(Y),3) or not np.all(s1>s0) or not np.all(N>=2):raise ValueError('invalid rest field')
    P=np.clip((X-s0)/(s1-s0)*(N-1),0,N-1-1e-6);I=P.astype(int);W=P-I;prod=int(N.prod());ii=[];jj=[];vv=[]
    for u in range(8):
     b=np.array([u&1,u>>1&1,u>>2&1]);ii.extend(range(len(X)));jj.extend(np.ravel_multi_index((I+b).T,N));vv.extend(np.prod(np.where(b,W,1-W),axis=1))
    A=sparse.coo_matrix((vv,(ii,jj)),shape=(len(X),prod)).tocsr();L=[]
    for ijk in np.ndindex(*N):
     for ax in range(3):
      if ijk[ax]+2>=N[ax]:continue
      v=np.zeros(prod);p=list(ijk)
      for k,m in enumerate([1,-2,1]):p[ax]=ijk[ax]+k;v[np.ravel_multi_index(p,N)]=m
      L.append(v)
    L=sparse.csr_matrix(np.asarray(L).reshape((-1,prod)))
    # Each observed pose may expose a different number of surface samples.
    # Balance specified frames upstream: the generic solver accepts physical
    # samples and weights, with no assumption about cameras, symmetry or skin.
    w=np.ones(len(Y)) if weights is None else np.asarray(weights,float)
    if w.shape!=Y.shape or not np.isfinite(w).all() or np.any(w<=0) or smooth<0 or ridge<0:raise ValueError('invalid sample weights or regularization')
    if ridge==0: # Honour an explicitly unregularised field, including rank-deficient fixtures.
        W=np.sqrt(w)
        R=lsqr(sparse.vstack([A.multiply(W[:,None]),smooth*L]),np.r_[Y*W,np.zeros(L.shape[0])],atol=1e-10,btol=1e-10,iter_lim=prod*3)[0]
    else:
        R=spsolve(A.T@A.multiply(w[:,None])+smooth**2*(L.T@L)+sparse.eye(prod)*ridge**2,A.T@(w*Y))
    if not np.isfinite(R).all():raise ValueError('rest field fit produced non-finite coefficients')
    return R,A@R
