"""Pure post-freeze extraction of the Q2/e22 observed visible color cue displacement.
A caller defines actual material/ROI/visibility support; this does not detect anatomy.
"""
import numpy as np

def _integer(x):return isinstance(x,(int,np.integer))and not isinstance(x,(bool,np.bool_))
def cue_centroid(mask,min_pixels=20):
    """Count genuine observed pixels and centroid (x,y) only if qualified."""
    a=np.asarray(mask)
    if a.ndim!=2 or a.dtype!=np.bool_ or not a.size:raise ValueError('nonempty boolean observed mask required')
    if not _integer(min_pixels)or min_pixels<1:raise ValueError('positive integer minimum pixels required')
    y,x=np.nonzero(a)
    return {'actualPixels':len(x),'centroidXY':[float(x.mean()),float(y.mean())]if len(x)>=min_pixels else None}
def _xy(a,name):
    z=np.asarray(a)
    if z.shape!=(2,)or z.dtype.kind not in 'iuf' or not np.isfinite(z).all():raise ValueError(f'{name}: require finite real two-dimensional point')
    return z.astype(float)
def shift_residual(observed,observed_neutral,predicted,predicted_neutral,*,missing_penalty=20.):
    """Prediction-neutral minus observation-neutral. A missing prediction incurs fixed
    per-coordinate penalty; a missing required observed/neutral row is not fit-eligible.
    Different forward observation operators may have separate neutral calibration.
    """
    target=_xy(observed,'observed')-_xy(observed_neutral,'observed_neutral')
    ref=_xy(predicted_neutral,'predicted_neutral')
    p=np.asarray(missing_penalty)
    if p.ndim or p.dtype.kind not in 'iuf' or not np.isfinite(p)or p<=0:raise ValueError('positive finite missing penalty required')
    if predicted is None:return np.array([float(p),float(p)])
    return (_xy(predicted,'predicted')-ref)-target
