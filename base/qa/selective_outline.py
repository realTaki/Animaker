"""Optional source-qualified native visible-owner outline, no geometry edits.

The returned boolean mask has the same fine-grid shape as the supplied owner
buffer. Compose/downsample separately as in the actual Q10/e3 experiment.
"""
import numpy as np
from scipy import ndimage as ndi


def _real(value, name):
    a = np.asarray(value)
    if a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite real nonboolean numeric data")
    a = a.astype(np.float64, copy=False)
    if not np.isfinite(a).all():
        raise ValueError(f"{name} overflows float64")
    return a


def selective_outline_mask(owner, depth_m, unit_normal, protected, roi, head_height_m):
    """Exterior + strong depth everywhere; protect tagged visible details.

    Registered single-layer OPAQUE native buffers only: integer nonnegative
    owner (0 background), finite metric camera depth, camera-view unit normals
    on foreground, boolean protected and ROI, positive physical head scale H.
    Returns a same-grid one-fine-pixel 4-connected dilated bool mask clipped to
    ROI. Caller qualifies owner/depth alignment and semantics; no hidden
    geometry or aesthetic preference is inferred. Inputs are never modified.
    """
    owner = np.asarray(owner)
    z = _real(depth_m, "depth")
    n = _real(unit_normal, "normal")
    p = np.asarray(protected)
    r = np.asarray(roi)
    scale = _real(head_height_m, "head height")
    if scale.ndim or scale <= 0:
        raise ValueError("finite positive scalar physical head height required")
    h = float(scale)
    if owner.ndim != 2 or min(owner.shape) < 2 or owner.dtype.kind not in "iu" or np.any(owner < 0):
        raise ValueError("nonnegative 2D integer native owner buffer required")
    if z.shape != owner.shape or n.shape != owner.shape + (3,) or p.shape != owner.shape or r.shape != owner.shape or p.dtype != bool or r.dtype != bool:
        raise ValueError("unaligned buffers or non-boolean protected/ROI")
    visible = owner > 0
    if np.any(p & ~visible) or np.any(np.abs(np.linalg.norm(n[visible], axis=-1)-1) > 1e-4):
        raise ValueError("protected background or non-unit visible normal")
    out = np.zeros(owner.shape, bool)
    try:
        with np.errstate(over="raise", invalid="raise"):
            for axis in (0, 1):
                a, b = [slice(None)]*2, [slice(None)]*2
                a[axis], b[axis] = slice(1, None), slice(None, -1)
                a, b = tuple(a), tuple(b)
                va, vb = visible[a], visible[b]
                both = va & vb
                dz = abs(z[a]-z[b])
                nd = (n[a]*n[b]).sum(-1) < np.cos(np.radians(50))
                edge = (va ^ vb) | (both & ((dz > .02*h) | (~(p[a] | p[b]) & ((dz > .01*h) | (nd & ((owner[a] != owner[b]) | (dz > .0025*h)))))))
                out[a] |= edge
                out[b] |= edge
    except FloatingPointError as exc:
        raise ValueError("nonfinite metric comparison") from exc
    return ndi.binary_dilation(out, iterations=1) & r
