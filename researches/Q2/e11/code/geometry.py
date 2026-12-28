"""Independently authored editable ear shell. Coordinates millimetres."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull
from scipy.ndimage import binary_erosion

W=H=640
S=2.2
ORIGIN=np.array([0.,0.,1400.])
TARGET=np.array([0.,0.,-15.])
NTH=32
# Six unique ring radii plus outer shared equator; centres each one vertex.
RAD=np.array([.18,.36,.54,.72,.86,.96,1.])
TH=np.arange(NTH)*2*np.pi/NTH
# 14 parameters: cXYZ, a,b, yaw, roll, lean, asymmetry, rim bow, front/back depth,
# helix relief and bowl relief. Rotations degrees, all distances mm.
NAMES=['cx','cy','cz','radius_u','radius_v','yaw','roll','lean','asym','rim_bow','front','back','helix','bowl']
def basis(q):
    al,ro,le=np.deg2rad(q[5:8])
    u=np.array([np.sin(al),np.cos(al),0.]);n=np.array([np.cos(al),-np.sin(al),0.]);v=np.array([0.,0.,1.])
    # Rotating plane within its own normal, then leaning around u.
    uu=u*np.cos(ro)-v*np.sin(ro); vv=u*np.sin(ro)+v*np.cos(ro)
    n2=n*np.cos(le)+vv*np.sin(le);v2=vv*np.cos(le)-n*np.sin(le)
    return uu,v2,n2

def mesh(q):
    q=np.asarray(q,float);C=q[:3];a,b=q[3:5];u,v,n=basis(q);asym,bow,front,back,helix,bowl=q[8:]
    # A smooth shared closed equator with fully analytic interior curvature.
    # shape asymmetry: upper ear wider than lobe. n rim bow vanishes at centre.
    def ring(r,side):
        ct=np.cos(TH);st=np.sin(TH)
        # sqrt cap produces tangent across common rim; bell modulation fades at equator.
        root=np.sqrt(np.maximum(0.,1-r*r))
        x=a*r*ct*(1+asym*r*st);y=b*r*st
        z=bow*r*r*(.65*ct+.35*ct*st)
        if side==1:
            # Helix ridge rises at r=.78; central depression contributes only interior.
            # Both terms multiplied by root so they vanish at common rim; cap back matches tangent.
            z=z+root*(front+helix*np.exp(-((r-.76)/.19)**2)-bowl*np.exp(-(r/.43)**2))
        else:z=z-root*back
        return C+x[:,None]*u+y[:,None]*v+z[:,None]*n
    # Construct P front pole + seven rings incl shared equator + six back rings descending + back pole.
    P=[C+(front+helix*np.exp(-(.76/.19)**2)-bowl)*n]
    for r in RAD:P.extend(ring(r,1))
    for r in RAD[-2::-1]:P.extend(ring(r,-1))
    P.append(C-back*n)
    P=np.asarray(P);F=[]
    R=2*len(RAD)-1
    for k in range(NTH):F.append((0,1+k,1+(k+1)%NTH))
    for j in range(R-1):
        s=1+j*NTH;t=s+NTH
        for k in range(NTH):
            l=(k+1)%NTH
            F.extend([(s+k,t+k,t+l),(s+k,t+l,s+l)])
    for k in range(NTH):F.append((len(P)-1,1+(R-1)*NTH+(k+1)%NTH,1+(R-1)*NTH+k))
    F=np.asarray(F,int)
    # u cross v = n, front fan outward by construction; verify signed volume.
    tri=P[F];vol=np.sum(np.einsum('ij,ij->i',tri[:,0],np.cross(tri[:,1],tri[:,2])))/6
    if vol<0:F=F[:,::-1]
    return P,F

def cam(yaw,elev=0):
    a,e=np.deg2rad([yaw,elev]);h=np.array([np.sin(a),-np.cos(a),0.])
    near=np.cos(e)*h+np.array([0,0,np.sin(e)]);right=np.array([np.cos(a),np.sin(a),0.]);up=np.cross(near,right)
    R=np.stack([right,up,near]);return R

def project(P,R):
    r=(P-TARGET)@R.T
    return np.c_[W/2+S*r[:,0],H/2-S*r[:,1],r[:,2]]
def raster(P,F,R,N=None,base=(225,216,201),canvas=None):
    q=project(P,R);tris=q[F];orig=P[F]
    v=np.cross(orig[:,1]-orig[:,0],orig[:,2]-orig[:,0]);v/=np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-20)
    if N is None:
        vv=np.zeros_like(P);aa=np.cross(orig[:,1]-orig[:,0],orig[:,2]-orig[:,0])
        for k in range(3):np.add.at(vv,F[:,k],aa)
        vv/=np.maximum(np.linalg.norm(vv,axis=1)[:,None],1e-20);N=vv[F]
    Z=np.full((H,W),-np.inf);ID=np.full((H,W),-1,np.int32);B=np.zeros((H,W,3),float)
    for k,(A,Bb,C) in enumerate(tris):
        lo=np.maximum(np.floor(np.minimum(np.minimum(A[:2],Bb[:2]),C[:2])).astype(int),0);hi=np.minimum(np.ceil(np.maximum(np.maximum(A[:2],Bb[:2]),C[:2])).astype(int),[W-1,H-1]);x0,y0=lo;x1,y1=hi
        if x1<x0 or y1<y0:continue
        U=np.stack([Bb[:2]-A[:2],C[:2]-A[:2]],axis=1);det=np.linalg.det(U)
        if abs(det)<1e-10:continue
        x,y=np.meshgrid(np.arange(x0,x1+1)+.5,np.arange(y0,y1+1)+.5)
        w=(np.stack([x-A[0],y-A[1]],axis=-1)@np.linalg.inv(U).T);b,c=w[...,0],w[...,1];a=1-b-c;d=a*A[2]+b*Bb[2]+c*C[2]
        zz=Z[y0:y1+1,x0:x1+1];m=(a>=-1e-9)&(b>=-1e-9)&(c>=-1e-9)&(d>zz)
        if not m.any():continue
        zz[m]=d[m];ID[y0:y1+1,x0:x1+1][m]=k
        nn=a[m,None]*N[k,0]+b[m,None]*N[k,1]+c[m,None]*N[k,2]
        # double-sided isolated source; face normal convention is kept, orient to camera for diagnostic light.
        nn/=np.maximum(np.linalg.norm(nn,axis=1)[:,None],1e-20)
        flip=(nn@R[2])<0;nn[flip]*=-1
        B[y0:y1+1,x0:x1+1][m]=nn
    return Z,ID,B

def image(Z,N,R,base=(224,215,203),light=(-.36,.75,.78)):
    L=np.asarray(light,float);L=L/np.linalg.norm(L)@R
    c=np.zeros((H,W,3),np.uint8)+np.array([38,43,54],np.uint8)
    m=np.isfinite(Z);shade=.40+.60*np.clip(N[m]@L,0,1)
    c[m]=np.rint(shade[:,None]*np.asarray(base)).clip(0,255).astype(np.uint8);return c
def support(P,R,D):
    q=project(P,R)[:,:2]
    return (q@D.T).max(0)
def mask_support(mask,D):
    y,x=np.where(mask)
    p=np.c_[x+.5,y+.5]
    return (p@D.T).max(0)
