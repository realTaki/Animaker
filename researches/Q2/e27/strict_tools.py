# Exact excerpt from Animake base/qa/strict_crossing_gate.py at a626f811.
import argparse,json,struct,sys,hashlib
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from fnmatch import fnmatch

def candidates(points,triangles,chosen):
    tri=points[triangles];cen=tri.mean(1);rad=np.linalg.norm(tri-cen[:,None],axis=2).max(1);tree=cKDTree(cen)
    lo=tri.min(1);hi=tri.max(1);keys=set();rmax=float(rad.max())
    for ix in np.flatnonzero(chosen):
        nb=np.asarray(tree.query_ball_point(cen[ix],float(rad[ix]+rmax+1e-12)),dtype=int)
        if not nb.size:continue
        keep=(nb!=ix)&(np.linalg.norm(cen[nb]-cen[ix],axis=1)<=rad[ix]+rad[nb]+1e-12)
        # Closed AABBs can meet at metric boundary in one axis (thin triangles).
        keep&=((hi[nb]>=lo[ix])&(lo[nb]<=hi[ix])).all(1);nb=nb[keep]
        if not nb.size:continue
        touch=(triangles[nb,:,None]==triangles[ix][None,None,:]).any(axis=(1,2))
        for j in nb[~touch]:keys.add((min(ix,int(j)),max(ix,int(j))))
    return np.asarray(sorted(keys),dtype=int).reshape(-1,2)
def penetrating(A,B,eps=1e-5):
    e1=B[:,1]-B[:,0];e2=B[:,2]-B[:,0];ret=np.zeros(len(A),bool)
    for k in range(3):
        o=A[:,k];ray=A[:,(k+1)%3]-o;h=np.cross(ray,e2);det=np.einsum('ij,ij->i',e1,h)
        # Scale the determinant test to local edge lengths; no global unit threshold.
        scale=np.linalg.norm(e1,axis=1)*np.linalg.norm(ray,axis=1)*np.linalg.norm(e2,axis=1)
        ok=(scale>0)&(np.abs(det)>scale*1e-9);f=np.divide(1.,det,out=np.zeros_like(det),where=ok)
        s=o-B[:,0];u=f*np.einsum('ij,ij->i',s,h);q=np.cross(s,e1)
        v=f*np.einsum('ij,ij->i',ray,q);t=f*np.einsum('ij,ij->i',e2,q)
        ret|=ok&(u>eps)&(v>eps)&(u+v<1-eps)&(t>eps)&(t<1-eps)
    return ret
def exact(points,faces,chosen):
    pairs=candidates(points,faces,chosen);t=points[faces]
    crossed=penetrating(t[pairs[:,0]],t[pairs[:,1]])|penetrating(t[pairs[:,1]],t[pairs[:,0]])
    return pairs[crossed]
def cross_exact(points_a,faces_a,points_b,faces_b,*,selected_a=None,selected_b=None):
    """Strict intersections between two *already posed* primitives in the same coordinates.

    Each mask limits its own primitive; both defaults select the whole primitive.
    Return pairs of original (face_a, face_b) zero-based indices, never internal
    contacts of either primitive. An empty selection is an untested domain and
    raises. Caller must apply actual transforms/skin/weights before invoking.
    Same geometric contact limitations as exact(); no swept collision guarantee.
    """
    def validate(points,faces,selected):
        p=np.asarray(points,dtype=float);f=np.asarray(faces)
        if p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all():
            raise ValueError('Expected finite Nx3 posed positions in one shared coordinate frame')
        if f.ndim!=2 or f.shape[1]!=3 or f.dtype.kind not in 'iu' or not len(f) or f.min()<0 or f.max()>=len(p):
            raise ValueError('Expected an integer, in-range, nonempty triangle index array')
        if selected is None:chosen=np.arange(len(f))
        else:
            s=np.asarray(selected)
            if s.dtype.kind!='b' or s.shape!=(len(f),):raise ValueError('Selection must be a boolean mask for this primitive')
            chosen=np.flatnonzero(s)
        if not len(chosen):raise ValueError('Empty selected region is not a passed collision gate')
        return p,f.astype(np.intp,copy=False),chosen
    a,fa,ia=validate(points_a,faces_a,selected_a)
    b,fb,ib=validate(points_b,faces_b,selected_b)
    # Offset B indices so only genuine shared indices within a single primitive
    # are disregarded by the existing gate. The result is then restricted to
    # A/B pairs and mapped back to their original IDs, including after ROI cuts.
    cut=len(ia);faces=np.vstack((fa[ia],fb[ib]+len(a)))
    pairs=exact(np.vstack((a,b)),faces,np.arange(len(faces))<cut)
    cross=pairs[(pairs[:,0]<cut)&(pairs[:,1]>=cut)]
    return np.column_stack((ia[cross[:,0]],ib[cross[:,1]-cut])).astype(np.intp,copy=False)

