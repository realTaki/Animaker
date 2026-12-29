"""Transparent geometric functions. Coordinates metres; no source rig metadata."""
import numpy as np
from scipy.spatial.transform import Rotation
def unit(x):
    n=np.linalg.norm(x);assert n>1e-12;return x/n
def rigid(X,Y):
    xc=X.mean(0);yc=Y.mean(0);u,s,vt=np.linalg.svd((X-xc).T@(Y-yc));R=vt.T@np.diag([1,1,np.linalg.det(vt.T@u.T)])@u.T;t=yc-R@xc
    err=np.linalg.norm(X@R.T+t-Y,axis=1)*1000
    return R,t,s,err
def unsigned_angle(a,b):
    return float(np.arccos(np.clip(abs(unit(a)@unit(b)),0,1))*180/np.pi)
def line_distance(X,p,n):
    n=unit(n);return float(np.linalg.norm((X-p)-n*((X-p)@n))*1000)
def orient(n):
    n=unit(n);return n if n[np.argmax(abs(n))]>0 else -n
def static_line(X):
    # Known native world lateral coordinate convention x; no native bone axis.
    longitudinal=unit(X[0].mean(0)-X[1].mean(0))
    L=np.array([1.,0.,0.]);axis=orient(L-longitudinal*(L@longitudinal))
    center=(X[0,:24].mean(0)+X[1,:24].mean(0))*.5
    return center,axis
def transforms(X,Y):
    a,t,s,e=rigid(X[0],Y[0]);b,u,S,E=rigid(X[1],Y[1])
    return a,t,a.T@b,a.T@(u-t),s,S,e,E
def dynamic_line(X,poses,prior):
    arr=[];rhs=[];fit=[]
    for Y in poses:
        a,t,R,z,s,S,e,E=transforms(X,Y)
        arr.append(np.eye(3)-R);rhs.append(z)
        fit.append({'marker_rigid_RMS_mm':[float(np.sqrt(np.mean(e*e))),float(np.sqrt(np.mean(E*E)))],
                    'relative_rotation_deg':float(Rotation.from_matrix(R).magnitude()*180/np.pi)})
    M=np.concatenate(arr);v=np.concatenate(rhs);U,s,Vt=np.linalg.svd(M,full_matrices=False);n=orient(Vt[-1])
    # Near-hinge line: truncate the weak axial direction deliberately, no claim of unique point.
    q=Vt[:2].T@((U[:,:2].T@v)/s[:2]);p=q+n*((prior-q)@n)
    ranks={'effective_rank':2,'singular_values':s.tolist(),'axial_null_ratio':float(s[-1]/s[-2]),'retained_condition':float(s[0]/s[1]),'actual_stacked_translation_residual_RMS_mm':float(np.sqrt(np.mean((M@p-v)**2))*1000)}
    return p,n,ranks,fit
def project_relative_rotation(R,n):
    # Best signed-angle rotation about this known line direction, measured R only.
    n=unit(n);a=float(np.trace(R)-n@R@n);b=float(n@np.array([R[2,1]-R[1,2],R[0,2]-R[2,0],R[1,0]-R[0,1]]))
    th=float(np.arctan2(b,a));return Rotation.from_rotvec(n*th).as_matrix(),th
