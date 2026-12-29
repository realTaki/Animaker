"""Optional Q10/e3 visible-owner selective line mask, source-scoped CPU helper.

Only for registered, single-layer OPAQUE native depth/flat-normal/owner buffers
with known visible owners. Not a material shader or final drawing oracle.
No hidden surface inference. Returns a new bool mask, no source buffer mutation.
"""
import numpy as np
from scipy import ndimage as ndi


def selective_outline_mask(owner, depth_m, unit_normal, protected, roi, head_height_m):
    """Frozen B rule: exterior + strong depth everywhere; protect tagged details.

    Parameters: 2-D integer nonnegative owner (0 background); same-shape finite
    metric camera depth; H×W×3 finite camera-view unit normals; same-shape bool
    protected/ROI; physical head scale H>0. Caller qualifies depth/owner alignment,
    opaque rendering, face-owner labels and normal convention independently.
    Output is the 2x-input-resolution mask with one fine-pixel 4-connected
    dilation (same frozen e3 comparison), restricted to caller's fixed ROI.
    """
    owner = np.asarray(owner)
    z = np.asarray(depth_m)
    n = np.asarray(unit_normal)
    p = np.asarray(protected)
    r = np.asarray(roi)
    h = float(head_height_m)
    if owner.ndim != 2 or min(owner.shape)<2 or not np.issubdtype(owner.dtype,np.integer) or np.any(owner<0):
        raise ValueError('nonnegative 2D integer native owner buffer required')
    if z.shape!=owner.shape or n.shape!=owner.shape+(3,) or p.shape!=owner.shape or r.shape!=owner.shape or p.dtype!=bool or r.dtype!=bool:
        raise ValueError('unaligned buffers or non-boolean protected/ROI')
    if not np.isfinite(h) or h<=0 or not np.isfinite(z).all() or not np.isfinite(n).all():
        raise ValueError('finite positive physical scale and finite numeric buffer required')
    visible=owner>0
    if np.any(p&~visible) or np.any(np.abs(np.linalg.norm(n[visible],axis=-1)-1)>1e-4):
        raise ValueError('protected background or non-unit visible normal')
    out=np.zeros(owner.shape,bool)
    for axis in (0,1):
        a,b=[slice(None)]*2,[slice(None)]*2
        a[axis],b[axis]=slice(1,None),slice(None,-1)
        a,b=tuple(a),tuple(b)
        va,vb=visible[a],visible[b]
        both=va&vb
        dz=abs(z[a]-z[b])
        nd=(n[a]*n[b]).sum(-1)<np.cos(np.radians(50))
        edge=(va^vb)|(both&((dz>.02*h)|(~(p[a]|p[b])&((dz>.01*h)|(nd&((owner[a]!=owner[b])|(dz>.0025*h)))))))
        out[a]|=edge
        out[b]|=edge
    return ndi.binary_dilation(out,iterations=1)&r
