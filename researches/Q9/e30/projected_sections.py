"""Pure post-freeze reusable calibrated projected metric sections (Q9/e30).
This measures observed foreground only; no 3D or semantic body part inference.
"""
import numpy as np

def _finite_scalar(a,name,positive=False):
    z=np.asarray(a)
    if z.ndim or z.dtype.kind not in 'iuf' or not np.isfinite(z)or(positive and z<=0):raise ValueError(f'invalid {name}')
    return float(z)
def slab_sections(mask,*,pixels_per_metre,horizontal_center_m,up_center_m,stations_m,half_slab_m):
    """Median physical lower/upper extent and summed occupied thickness (mm).
    Orthographic known frame: stations are in camera-horizontal projected metres,
    up-axis ordinate known. Same physical slab for distinct source pixel resolutions.
    Returns explicitly invalid record if no sampled column, a column has no support,
    or measured foreground transverse extent crosses actual image border. Does not
    invent hidden support or identify anatomical circumference/digit ownership.
    """
    m=np.asarray(mask)
    if m.ndim!=2 or m.dtype!=np.bool_ or not m.size:raise ValueError('nonempty boolean observed mask required')
    s=_finite_scalar(pixels_per_metre,'pixels_per_metre',True);o=_finite_scalar(horizontal_center_m,'horizontal_center_m');up=_finite_scalar(up_center_m,'up_center_m');half=_finite_scalar(half_slab_m,'half_slab_m',True)
    st=np.asarray(stations_m)
    if st.ndim!=1 or not len(st)or st.dtype.kind not in 'iuf' or not np.isfinite(st).all()or len(np.unique(st))!=len(st):raise ValueError('finite unique station positions required')
    H,W=m.shape;x=o+(np.arange(W)+.5-W/2)/s;out={}
    for q in st:
        col=np.flatnonzero(abs(x-q)<=half);rows=[];clip=False
        for i in col:
            y=np.flatnonzero(m[:,i])
            if len(y):
                clip|=bool(y[0]==0 or y[-1]==H-1)
                rows.append([(up+(H/2-(y[-1]+1))/s)*1000,(up+(H/2-y[0])/s)*1000,len(y)/s*1000])
        valid=bool(len(col)>0 and len(rows)==len(col)and not clip and col.min()>0 and col.max()<W-1)
        out[str(q)]={'physicalSlabColumns':len(col),'actualVisibleColumns':len(rows),'actualTransverseClipping':clip,'qualified':valid,'observedOuterLowHighTotalThicknessMM':np.median(rows,axis=0).tolist()if valid else None}
    return out

def section_delta_residual(target,target_neutral,predicted,predicted_neutral,*,missing_mm=15.):
    """Three explicit calibrated extent/occupied-thickness values with neutral correction.
    Candidate missing rows pay fixed penalty. Target neutral and observed data mandatory."""
    def f(q,name):
        a=np.asarray(q)
        if a.shape!=(3,)or a.dtype.kind not in 'iuf' or not np.isfinite(a).all():raise ValueError('invalid '+name+' section triplet')
        return a.astype(float)
    t=f(target,'target')-f(target_neutral,'target-neutral');n=f(predicted_neutral,'predicted-neutral')
    p=_finite_scalar(missing_mm,'missing_mm',True)
    return np.array([p,p,p])if predicted is None else (f(predicted,'predicted')-n)-t
