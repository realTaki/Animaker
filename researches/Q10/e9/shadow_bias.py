"""Native visible receiver directional hard-shadow comparison; no source truth inputs.
Light-space map stores highest metric depth toward light.
"""
import numpy as np

def masks(lightmap,receiver_xyz,receiver_unit_normal,texel_m,mode):
    """Same nearest shadow-map texel, same half-texel bias. B has a bounded plane correction.
    lightmap is a 2D orthographic single-depth map in metres toward light;
    xyz[:,0:2] are top-down light screen coordinates and z is metric depth toward light.
    n is actual visible geometric receiver normal in light axes (right/up/toward).
    n dot toward <.25 uses the original constant bias. No ray/hidden data argument.
    """
    zmap=np.asarray(lightmap);p=np.asarray(receiver_xyz);n=np.asarray(receiver_unit_normal);t=float(texel_m)
    assert zmap.ndim==2 and p.ndim==2 and p.shape[1]==3 and p.shape==n.shape and t>0
    assert np.isfinite(p).all() and np.isfinite(n).all()
    xy=np.floor(p[:,:2]).astype(int);x,y=xy.T
    inside=(x>=0)&(y>=0)&(x<zmap.shape[1])&(y<zmap.shape[0])
    out=np.zeros(len(p),bool)
    z=np.full(len(p),-np.inf);z[inside]=zmap[y[inside],x[inside]]
    nz=n[:,2];plane=nz>=.25
    delta=np.zeros(len(p),float)
    if mode=='B':
        dx=(x+.5-p[:,0])*t;dy=-(y+.5-p[:,1])*t
        delta[plane]=-(n[plane,0]*dx[plane]+n[plane,1]*dy[plane])/nz[plane]
        delta=np.clip(delta,-1.5*t,1.5*t)
    elif mode!='A':
        raise ValueError('unknown shadow method')
    out[inside]=z[inside]-(p[inside,2]+delta[inside])>.5*t
    return out,inside,delta,plane
