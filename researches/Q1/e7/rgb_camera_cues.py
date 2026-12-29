"""Pure post-freeze reusable observations and deterministic yaw score ranking from Q1/e7.
No geometry, camera truth, source-specific model, automatic landmark detection or noise claims.
"""
import numpy as np

def _rgb(a):
    a=np.asarray(a)
    if a.ndim!=3 or a.shape[2]!=3 or a.dtype!=np.uint8 or not a.size:raise ValueError('nonempty uint8 RGB required')
    return a

def _int(x):
    return isinstance(x,(int,np.integer))and not isinstance(x,(bool,np.bool_))

def flat_background_foreground(rgb,background=(240,240,240)):
    a=_rgb(rgb)
    if len(background)!=3 or any(not _int(x)or not 0<=x<=255 for x in background):raise ValueError('background is RGB byte tuple')
    return np.any(a!=np.asarray(background,dtype=np.uint8),axis=2)

def chromatic_region(rgb,*,primary=0,minimum=120,excess=(80,80),row_bounds=None):
    """Within fixed explicit ROI, primary channel exceeds both others by assigned thresholds.
    Channel order for excess is sorted remaining RGB channel indices. Calibrate thresholds
    against genuine visible stable material; no automatic semantic identity/visibility."""
    a=_rgb(rgb)
    if not _int(primary)or primary not in (0,1,2)or not _int(minimum)or not 0<=minimum<=255:raise ValueError('invalid chromatic controls')
    if len(excess)!=2 or any(not _int(x)or not 0<=x<=255 for x in excess):raise ValueError('invalid channel excess')
    lo,hi=(0,a.shape[0])if row_bounds is None else row_bounds
    if not _int(lo)or not _int(hi)or not 0<=lo<hi<=a.shape[0]:raise ValueError('invalid row interval')
    q=a.astype(np.int16);others=[x for x in range(3)if x!=primary];y=np.arange(a.shape[0])[:,None]
    return (q[:,:,primary]>=minimum)&(q[:,:,primary]-q[:,:,others[0]]>=excess[0])&(q[:,:,primary]-q[:,:,others[1]]>=excess[1])&(y>=lo)&(y<hi)

def rank_yaw_scores(scores, min_iou=.75):
    """Given finite (IoU, actual candidate yaw) observations, sort highest IoU then low yaw.
    Duplicates retained, as in a clipped local search. Margin is cue-scale-specific, not
    calibrated yaw confidence. A threshold from one source/region is not universal."""
    q=np.asarray(scores)
    if q.ndim!=2 or q.shape[1]!=2 or len(q)<2 or q.dtype.kind not in 'iuf' or not np.isfinite(q).all():raise ValueError('need finite score,yaw rows')
    if np.any((q[:,0]<0)|(q[:,0]>1)):raise ValueError('IoU outside [0,1]')
    if isinstance(min_iou,(bool,np.bool_))or not np.isscalar(min_iou)or not np.isfinite(min_iou)or not 0<=min_iou<=1:raise ValueError('invalid cue threshold')
    v=sorted([(float(x),float(y))for x,y in q],key=lambda z:(-z[0],z[1]))
    s,y=v[0]
    return {'yaw':y,'IoU':s,'margin':s-v[1][0],'qualified':bool(s>=min_iou)}
