"""Pure post-freeze extraction from Q9/e26 actual body section measurement.
Works on a qualified observed binary image only; no camera/semantic identity/geometry.
"""
import numpy as np

def observed_section_endpoints(mask, station, *, axis='row', support=None, half_band=1, min_valid=None):
    """Median of actual minimum and maximum occupied pixel indices across a band.
    axis='row' fixes image y, returns x; 'column' fixes x, returns y.
    support is optional half-open pixel interval in the measured coordinate.
    Require at least min_valid actual occupied band samples (default all).
    Returns None on insufficient observed support; does not bridge hidden silhouette.
    Coordinates are projected pixel endpoints, not 3D circumference.
    """
    m=np.asarray(mask)
    if m.ndim!=2 or m.dtype!=np.bool_ or not m.size:
        raise ValueError("mask must be a nonempty binary boolean image")
    if axis not in ('row','column'):raise ValueError("invalid axis")
    if axis=='column':m=m.T
    def integer(v):return isinstance(v,(int,np.integer))and not isinstance(v,(bool,np.bool_))
    if not integer(station)or not integer(half_band)or half_band<0:
        raise ValueError("station and half_band must be integer, half_band>=0")
    a,b=(0,m.shape[1])if support is None else support
    if not integer(a)or not integer(b)or not 0<=a<b<=m.shape[1]:
        raise ValueError("invalid measured coordinate support interval")
    n=2*half_band+1
    req=n if min_valid is None else min_valid
    if not integer(req)or not 1<=req<=n:raise ValueError("invalid required observed band count")
    if not 0<=station<m.shape[0]or station-half_band<0 or station+half_band>=m.shape[0]:
        raise ValueError("band exceeds image")
    rows=[]
    for j in range(station-half_band,station+half_band+1):
        x=np.flatnonzero(m[j,a:b])+a
        if x.size:rows.append((float(x[0]),float(x[-1])))
    return None if len(rows)<req else np.median(rows,axis=0).tolist()

def bright_background_mask(rgb, threshold=240):
    """Simple observed RGB foreground predicate used on actual known clay views.
    Requires explicit uniform bright-background capture; not general segmentation.
    A source object pixel too bright can disappear; check actual image contrast.
    """
    a=np.asarray(rgb)
    if a.ndim!=3 or a.shape[-1]!=3 or a.dtype!=np.uint8 or not a.size:
        raise ValueError("rgb must be a nonempty uint8 RGB image")
    if not isinstance(threshold,(int,np.integer))or isinstance(threshold,(bool,np.bool_))or not 0<threshold<256:
        raise ValueError("threshold must be integer 1..255")
    return np.any(a<threshold,axis=2)
