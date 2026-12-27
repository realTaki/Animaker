"""Two corresponding CLOSED 3D margin loops, never spokes of one shared radial field.

The aperture is where the exposed globe ends. The outer margin describes the
skin/lash envelope and can end somewhere else along the rim tangent. These
functions construct geometry, not pigment masks. Array axes 0..1 define an
oriented chart chosen by the caller; axis 2 is physical depth. No character
names, camera, length scale or preferred left/right hand is assumed.
"""
import numpy as np

def _ring(p):
    raw=np.asarray(p)
    if raw.dtype.kind not in "fiu":raise ValueError("finite real point coordinates required")
    p=np.asarray(raw,dtype=float)
    if p.ndim!=2 or p.shape[1]!=3 or len(p)<4 or not np.isfinite(p).all():
        raise ValueError("finite n×3 closed polyline with >=4 distinct stations required")
    if len(np.unique(p,axis=0))!=len(p):
        raise ValueError("repeated closed-rail position")
    return p

def station_ring(points, anchors, counts):
    """Interpolate 3D arc length BETWEEN explicitly nominated semantic anchors.
    Return a cycle without a duplicated closing point. Caller gives the same
    anatomical station labels/order on each loop, not the same polar angle.
    """
    p=_ring(points); a=np.asarray(anchors); n=np.asarray(counts)
    if a.ndim!=1 or len(a)<2 or a.shape!=n.shape or a.dtype.kind not in "iu" or n.dtype.kind not in "iu" or np.any(n<1) or len(set(a))!=len(a) or np.any(a<0) or np.any(a>=len(p)):raise ValueError("unique ordered anchors and positive integer sample counts required")
    if not 4<=sum(map(int,n))<=1_000_000:raise ValueError("closed rail requires 4..1000000 stations")
    a=a.astype(np.intp);lengths=(np.roll(a,-1)-a)%len(p)
    if lengths.sum()!=len(p):raise ValueError("anchors must describe one forward tour of the input ring")
    out=[]
    for idx,steps,k in zip(a,lengths,n):
        part=p[(idx+np.arange(steps+1))%len(p)]
        with np.errstate(over="ignore",invalid="ignore"):
            length=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(part,axis=0),axis=1))]
        if not np.isfinite(length).all() or np.any(np.diff(length)<=0):raise ValueError("non-finite/unresolved physical arc length")
        sample=np.arange(k)/k*length[-1];out.append(np.stack([np.interp(sample,length,part[:,j]) for j in range(3)],axis=-1))
    result=np.concatenate(out)
    if not np.isfinite(result).all() or len(np.unique(result,axis=0))!=len(result):raise ValueError("nonfinite or indistinguishable output stations")
    return result

def make_layers(aperture, outer, *, clearance, protected_lower, blend=.5, depth_lift=0.):
    """Return (outer, between, aperture), preserving ALL tangential offsets.
    Optional positive wall clearance applies only at the requested stations
    and only along the outward normal in chart axes 0..1. Enforce caller's
    length unit, finite data, order, and non-zero local chart tangent. Catching
    coplanar/contact/collision still belongs to exported-mesh QA.
    """
    A=_ring(aperture).copy(); G=_ring(outer).copy()
    if A.shape!=G.shape:raise ValueError("margin loops must have corresponding stations")
    ids=np.asarray(protected_lower)
    if ids.ndim!=1 or (len(ids) and (ids.dtype.kind not in 'iu' or min(ids)<0 or max(ids)>=len(A) or len(set(ids))!=len(ids))):raise ValueError("invalid protected rail stations")
    if not np.isfinite([clearance,blend,depth_lift]).all() or clearance<0 or not 0<=blend<=1:raise ValueError('invalid clearance, blend or lift')
    # Unresolved underflow/overflow is not a usable geometric measurement.
    # Use independent winding signs, not their potentially overflowing product.
    with np.errstate(over="ignore",invalid="ignore",divide="ignore"):
        def orient(h):
            x,y=(h[:,:2]-h[0,:2]).T
            return np.sum(x*np.roll(y,-1)-y*np.roll(x,-1))
        area=orient(A);outer_area=orient(G)
        if not np.isfinite([area,outer_area]).all() or not area or not outer_area or np.signbit(area)!=np.signbit(outer_area):raise ValueError("finite, nonzero and matching chart winding required")
        tangent=np.roll(A[:,:2],-1,axis=0)-np.roll(A[:,:2],1,axis=0);N=np.stack([tangent[:,1],-tangent[:,0]],1);length=np.linalg.norm(N,axis=1)
        if not np.isfinite(length).all() or np.any(length<=0):raise ValueError("non-finite/zero chart tangent")
        N/=length[:,None];N*=np.sign(area);gap=np.sum((G[:,:2]-A[:,:2])*N,axis=1)
        if not np.isfinite(gap).all():raise ValueError("invalid physical wall gap")
        if len(ids):G[ids,:2]+=np.maximum(0,clearance-gap[ids])[:,None]*N[ids]
        middle=(1-blend)*G+blend*A;middle[:,2]+=depth_lift
        if not np.isfinite(G).all() or not np.isfinite(middle).all():raise ValueError("nonfinite physical layer")
    return [G,middle,A]

def visible_edge_samples(mask, x, *, edge, domain=None):
    """Measured upper/lower edge in each *observed* source column, not a convex hull.
    Interpolate only between adjacent supported columns; return nan if outside,
    missing, or marked occluded. Intended for a presegmented single component.
    Pixel coordinates are centered at integer locations.
    """
    m=np.asarray(mask); x=np.asarray(x,dtype=float)
    if m.ndim!=2 or not all(m.shape) or m.dtype!=bool or x.ndim!=1 or edge not in ('upper','lower') or not np.isfinite(x).all():raise ValueError("2D bool foreground, finite 1D x, upper/lower edge required")
    visible=m.any(axis=0)
    if domain is not None:
        d=np.asarray(domain)
        if d.dtype!=bool or d.shape!=visible.shape:raise ValueError("domain must be width-length bool")
        visible&=d
    y=np.argmax(m,axis=0) if edge=='upper' else m.shape[0]-1-np.argmax(m[::-1],axis=0)
    out=np.full(len(x),np.nan);v=np.flatnonzero((x>=0)&(x<=m.shape[1]-1))
    lo=np.floor(x[v]).astype(int);hi=np.ceil(x[v]).astype(int);ok=visible[lo]&visible[hi]
    z=x[v[ok]]-lo[ok];out[v[ok]]=(1-z)*y[lo[ok]]+z*y[hi[ok]]
    return out
