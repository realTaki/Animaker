"""Fit one rest-space scalar material across all calibrated observations.
Input: physical points, target values in [-1,1], bounds, voxel counts.
No view, pose or private dataset is assumed; callers pre-register training frames.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import lsqr
def fit_field(X,Y,bounds,shape,smooth=1.7,ridge=.42):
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
    L=sparse.csr_matrix(L);F=sparse.vstack([A,L*smooth,sparse.eye(prod)*ridge]);R=lsqr(F,np.r_[Y,np.zeros(L.shape[0]+prod)],atol=1e-6,btol=1e-6,iter_lim=200)[0]
    return R,A@R
