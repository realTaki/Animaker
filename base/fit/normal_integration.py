"""Depth of the visible surface from a normal map, one smooth region at a time.

    depth, piece, info = integrate(mask, normal, labels, low, high)

The method that passed all gates of researches/Q2/e9: slopes from the normals are added up inside each region, never across
a border between two parts or a fold of more than 50 degrees, and every region is then moved as a whole as near to the
viewer as the outlines allow. There it took the depth error of a known game face from 16.2 to 9.2 mm with generated maps, and from
16.2 to 4.0 mm with exact ones; joining everything into one region made it worse than the outlines alone (23.7 mm).

  mask     bool picture of the figure
  normal   camera-space vectors (right, up, towards the viewer), for example `decode()` of guidance_maps.py
  labels   whole number per pixel: skin, eye white, iris, hair ... Regions never cross a label. Give parts that hide one
           another (the jaw in front of the neck) different labels too: across such an edge the slopes add up to a wrong
           depth. On a whole Willow head seen from the front, cutting the labels where the true depth jumps changed the
           error from 44 to 5 mm; that is the best case, and the outlines alone gave 18 mm.
  low, high   depth limits per pixel of the mask, in pixels towards the viewer. `outline_limits` reads them from the
           outlines of other views.

For a head that already has a mesh, `seat(depth, region, mesh_depth)` then moves each region onto that mesh.

All lengths are in pixels of the picture. The result is a set of visible points, not a closed or editable mesh, and depth
between two regions is only as good as `low` and `high`. Eyes and thin layers need their own placement.
"""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from scipy import sparse
from scipy.sparse import csgraph
from scipy.sparse.linalg import spsolve


@dataclass(frozen=True)
class Settings:
    """The frozen values of Q2/e9."""
    grazing: float = .12        # smallest part of a normal that must point at the viewer
    fold_deg: float = 50.       # neighbours whose normals differ more are not joined
    quantile: float = .05       # share of a region's pixels that may lie outside the limits
    widen_px: int = 1           # how much the other outlines are widened before they limit the depth


def _others(views, which, settings):
    if settings.widen_px < 0:
        raise ValueError('widen_px cannot be negative')
    R = np.asarray(views[which][0], float)
    widen = lambda o: ndi.binary_dilation(o, iterations=settings.widen_px) if settings.widen_px else np.asarray(o, bool)  # SciPy reads 0 as "until nothing changes"
    return [(np.asarray(r) @ R.T, widen(o)) for i, (r, o) in enumerate(views) if i != which]


def _inside(others, x, y, z, W):
    """Which points of one view fall inside every other outline."""
    ok = np.ones(np.broadcast_shapes(x.shape, z.shape), bool)
    for T, mask in others:
        u = np.floor(T[0, 0] * x + T[0, 1] * y + T[0, 2] * z + W / 2).astype(int)
        v = np.floor(W / 2 - (T[1, 0] * x + T[1, 1] * y + T[1, 2] * z)).astype(int)
        ok &= (u >= 0) & (u < W) & (v >= 0) & (v < W) & mask[v.clip(0, W - 1), u.clip(0, W - 1)]
    return ok


def outline_limits(views, which, settings=Settings()):
    """(low, high) pictures for view `which`: how near and far each pixel can be without leaving another view's outline.

    `views` is a list of (R, mask): R maps world axes to right, up and towards the viewer; all masks are square, equally
    large and share scale and centre. Pixels that no depth satisfies are NaN.
    """
    R, m = np.asarray(views[which][0], float), views[which][1]
    W = m.shape[0]
    if any(v[1].shape != (W, W) for v in views):
        raise ValueError('all outlines must be square and equally large')
    Y, X = np.nonzero(m)
    x, y = X + .5 - W / 2, W / 2 - Y - .5
    depths = np.arange(-W // 2, W // 2 + 1, dtype=float)
    lo, hi = np.full(len(X), np.inf), np.full(len(X), -np.inf)
    others = _others(views, which, settings)
    for start in range(0, len(X), 256):
        part = slice(start, start + 256)
        ok = _inside(others, x[part, None], y[part, None], depths[None], W)
        lo[part], hi[part] = np.where(ok, depths, np.inf).min(1), np.where(ok, depths, -np.inf).max(1)
    low, high = np.full(m.shape, np.nan), np.full(m.shape, np.nan)
    ok = np.isfinite(lo) & np.isfinite(hi)
    low[Y[ok], X[ok]], high[Y[ok], X[ok]] = lo[ok], hi[ok]
    return low, high


def outline_support(views, which, depth, settings=Settings()):
    """What the region counts of `integrate` do not show: pixels whose depth falls outside another view's outline, and pixels
    whose allowed depths have a gap (an arm in front of the body), which `outline_limits` bridges."""
    m = np.isfinite(depth)
    W, (Y, X) = m.shape[0], np.nonzero(m)
    x, y, depths = X + .5 - W / 2, W / 2 - Y - .5, np.arange(-W // 2, W // 2 + 1, dtype=float)
    others, gaps = _others(views, which, settings), 0
    for start in range(0, len(X), 256):
        part = slice(start, start + 256)
        ok = np.pad(_inside(others, x[part, None], y[part, None], depths[None], W), ((0, 0), (1, 0))).astype(np.int8)
        gaps += int(((np.diff(ok, axis=1) == 1).sum(1) > 1).sum())
    return {'pixels': len(X), 'outside_another_outline': int((~_inside(others, x, y, depth[m], W)).sum()), 'limits_with_a_gap': gaps}


def seat(depth, region, reference):
    """Move every region as a whole to the median of a depth picture you trust, such as the render of the current mesh."""
    out = depth.copy()
    for k in np.unique(region[region >= 0]):
        at = region == k
        gap = (reference - depth)[at]
        if np.isfinite(gap).any():
            out[at] += np.nanmedian(gap)
    return out


def integrate(mask, normal, labels, low, high, settings=Settings()):
    """(depth picture with NaN outside, region number per pixel or -1, counts and the fit error).

    A pixel without a direction or without limits gets no depth. Every region goes as near to the viewer
    as the limits of all but 5% of its pixels allow; a region of one pixel therefore sits on its upper limit and says nothing
    more (`single_pixels` counts them). `regions_outside_limits` counts regions that fit nowhere, `pixels_outside_limits` single
    pixels of any region; `outline_support` checks the result against the other outlines.
    """
    mask, normal, labels, low, high = np.asarray(mask, bool), np.asarray(normal), np.asarray(labels), np.asarray(low, float), np.asarray(high, float)
    shape = mask.shape
    if normal.shape != (*shape, 3) or any(a.shape != shape for a in (labels, low, high)):
        raise ValueError('mask, normal, labels and limits must be the same picture')
    if (low > high)[mask].any():
        raise ValueError('low is above high; larger is nearer to the viewer')
    given, mask = int(mask.sum()), mask & np.isfinite(low) & np.isfinite(high) & np.isfinite(normal).all(2) & (np.abs(normal).max(2) > 0)
    Y, X = np.nonzero(mask)
    if not len(Y):
        raise ValueError('no pixel has both a direction and limits')
    count, lo, hi = len(Y), low[mask], high[mask]
    index = np.full(shape, -1, np.int32)
    index[mask] = np.arange(count)
    n = normal[mask].astype(float)
    nz = n[:, 2]
    slopes = -n[:, 0] / np.maximum(nz, settings.grazing), n[:, 1] / np.maximum(nz, settings.grazing)
    first, second, step, weight, cut = [], [], [], [], {'grazing': 0, 'label': 0, 'fold': 0}
    for (dy, dx), slope in zip(((0, 1), (1, 0)), slopes):
        i = np.flatnonzero((Y + dy < shape[0]) & (X + dx < shape[1]))
        j = index[Y[i] + dy, X[i] + dx]
        i, j = i[j >= 0], j[j >= 0]
        seen = (nz[i] > settings.grazing) & (nz[j] > settings.grazing)
        same = labels[Y[i], X[i]] == labels[Y[j], X[j]]
        flat = np.einsum('ij,ij->i', n[i], n[j]) >= np.cos(np.radians(settings.fold_deg))
        for key, bad in (('grazing', ~seen), ('label', seen & ~same), ('fold', seen & same & ~flat)):
            cut[key] += int(bad.sum())
        i, j = i[seen & same & flat], j[seen & same & flat]
        first.append(i)
        second.append(j)
        step.append(.5 * (slope[i] + slope[j]))
        weight.append(np.minimum(nz[i], nz[j]) ** 2)
    i, j, g, w = (np.concatenate(a) for a in (first, second, step, weight))
    pieces, piece = csgraph.connected_components(sparse.coo_matrix((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), shape=(count, count)).tocsr(), directed=False)
    root = np.full(pieces, count, int)
    np.minimum.at(root, piece, np.arange(count))
    size = np.bincount(piece, minlength=pieces)
    # Weighted least squares on the slopes; one pixel of every region is held at zero.
    A = sparse.coo_matrix((np.r_[w, w, -w, -w, np.ones(pieces)], (np.r_[i, j, i, j, root], np.r_[i, j, j, i, root])), shape=(count, count)).tocsc()
    b = np.zeros(count)
    np.add.at(b, i, -w * g)
    np.add.at(b, j, w * g)
    z = spsolve(A, b)
    if not np.isfinite(z).all() or np.abs(z[root]).max() > 1e-7:
        raise RuntimeError('the slopes could not be added up')
    left = z[j] - z[i] - g
    order, end, outside = np.argsort(piece, kind='stable'), np.r_[0, np.cumsum(size)], 0
    for k in range(pieces):
        at = order[end[k]:end[k + 1]]
        a, c = float(np.quantile(lo[at] - z[at], 1 - settings.quantile)), float(np.quantile(hi[at] - z[at], settings.quantile))
        outside += a > c
        z[at] += c if a <= c else .5 * (a + c)
    depth, region = np.full(shape, np.nan), np.full(shape, -1, np.int32)
    depth[mask], region[mask] = z, piece
    return depth, region, {'pixels': count, 'left_out': given - count, 'regions': int(pieces), 'largest_region': int(size.max()), 'single_pixels': int((size == 1).sum()),
                           'joins': len(i), 'cut': cut, 'regions_outside_limits': int(outside),
                           'pixels_outside_limits': int(((z < lo - 1e-9) | (z > hi + 1e-9)).sum()),
                           'slope_rms': float(np.sqrt(np.sum(w * left ** 2) / np.sum(w))) if len(i) else None}
