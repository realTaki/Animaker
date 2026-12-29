"""Exact original native camera/raster/clay functions; no GLB CLI consumer necessary."""
import numpy as np

class Camera:
    """Looks at `target` from `yaw` degrees round and `pitch` degrees up; `span` is the picture height in metres at the target."""

    def __init__(self, target, span, yaw=0., pitch=0., size=(900, 800), distance=None):
        a, e = np.radians([yaw, pitch])
        back = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
        right = np.array([np.cos(a), 0., -np.sin(a)])
        self.axes = np.array([right, np.cross(back, right), back])  # right, up, towards the camera
        self.target, self.span, self.size, self.distance = np.asarray(target, float), float(span), tuple(size), distance
        self.yaw, self.pitch = float(yaw), float(pitch)

    def __call__(self, points):
        """Pixel x, pixel y (down) and nearness (larger is closer, linear across a triangle in the picture)."""
        q = (points - self.target) @ self.axes.T
        k = 1. if self.distance is None else self.distance / (self.distance - q[:, 2])
        if self.distance is not None and q[:, 2].max() >= self.distance:
            raise ValueError('part of the model is behind the camera')
        s = self.size[0] / self.span * k
        return np.c_[self.size[1] / 2 + q[:, 0] * s, self.size[0] / 2 - q[:, 1] * s, q[:, 2] if self.distance is None else k]

    def towards(self, near):
        """Metres from the target plane towards the camera."""
        return near if self.distance is None else self.distance * (1 - 1 / near)

    def describe(self):
        return {'yaw_deg': self.yaw, 'pitch_deg': self.pitch, 'projection': 'orthographic' if self.distance is None else 'perspective',
                'distance_m': self.distance, 'target_m': self.target.tolist(), 'picture_height_m': self.span,
                'pixels': [self.size[1], self.size[0]], 'pixels_per_metre_at_target': self.size[0] / self.span,
                'axes_right_up_back': self.axes.tolist()}


def _runs(first, count):
    """Numbers first..first+count-1 of every run in one list, with the run each belongs to."""
    run = np.repeat(np.arange(len(count)), count)
    return run, np.arange(len(run)) - np.repeat(np.cumsum(count) - count, count) + first[run]


def raster(xyz, tri, size, one_sided=False, chunk=1_000_000):
    """Nearest triangle (-1 where empty), its corner weights and the nearness at every pixel centre.

    `xyz` comes from a Camera. Triangles marked `one_sided` (one value or one per triangle) are left out when they face away.
    """
    h, w = size
    p = xyz[tri]
    area = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 1, 1] - p[:, 0, 1]) * (p[:, 2, 0] - p[:, 0, 0])
    lo = np.maximum(np.ceil(p[:, :, :2].min(1) - .5), 0).astype(int)
    hi = np.minimum(np.floor(p[:, :, :2].max(1) - .5), [w - 1, h - 1]).astype(int)
    facing = (area < 0) | ~np.broadcast_to(np.asarray(one_sided, bool), len(tri))  # y points down, so facing us is negative
    ids = np.flatnonzero((np.abs(area) > 1e-12) & (hi >= lo).all(1) & facing)
    near, best, bary = np.full(h * w, -np.inf), np.full(h * w, -1), np.zeros((h * w, 3))
    # Every pixel row of every triangle, then the stretch of pixel centres inside it on that row.
    run, y = _runs(lo[ids, 1], hi[ids, 1] - lo[ids, 1] + 1)
    t = ids[run]
    left, right = np.full(len(t), np.inf), np.full(len(t), -np.inf)
    for k in range(3):
        a, b = p[t, k], p[t, (k + 1) % 3]
        d = b[:, 1] - a[:, 1]
        with np.errstate(divide='ignore', invalid='ignore'):
            f = (y + .5 - a[:, 1]) / d
        on = (d != 0) & (f >= -1e-9) & (f <= 1 + 1e-9)
        x = a[on, 0] + f[on] * (b[on, 0] - a[on, 0])
        left[on], right[on] = np.minimum(left[on], x), np.maximum(right[on], x)
    ok = right >= left
    t, y, left, right = t[ok], y[ok], left[ok], right[ok]
    x0 = np.maximum(np.ceil(left - .5 - 1e-7), 0).astype(int)
    x1 = np.minimum(np.floor(right - .5 + 1e-7), w - 1).astype(int)
    ok = x1 >= x0
    t, y, x0, count = t[ok], y[ok], x0[ok], (x1 - x0 + 1)[ok]
    total, start = np.cumsum(count), 0
    while start < len(t):
        stop = max(start + 1, int(np.searchsorted(total, (total[start - 1] if start else 0) + chunk)))
        run, x = _runs(x0[start:stop], count[start:stop])
        tt, yy = t[start:stop][run], y[start:stop][run]
        a, b, c = p[tt, 0], p[tt, 1], p[tt, 2]
        px, py, s = x + .5, yy + .5, area[tt]
        u = ((c[:, 0] - b[:, 0]) * (py - b[:, 1]) - (c[:, 1] - b[:, 1]) * (px - b[:, 0])) / s
        v = ((a[:, 0] - c[:, 0]) * (py - c[:, 1]) - (a[:, 1] - c[:, 1]) * (px - c[:, 0])) / s
        z, at = u * a[:, 2] + v * b[:, 2] + (1 - u - v) * c[:, 2], yy * w + x
        ahead = np.flatnonzero(z > near[at])
        order = ahead[np.lexsort((-tt[ahead], z[ahead], at[ahead]))]  # equal depth: the lower triangle number wins
        if len(order):
            pick = order[np.r_[np.flatnonzero(np.diff(at[order])), len(order) - 1]]
            near[at[pick]], best[at[pick]], bary[at[pick]] = z[pick], tt[pick], np.c_[u[pick], v[pick], 1 - u[pick] - v[pick]]
        start = stop
    return best.reshape(h, w), bary.reshape(h, w, 3), near.reshape(h, w)


def clay(points, tri, hit, camera, light=(-.45, .55, .7)):
    """Flat grey shading by the real triangle normals, lit from the upper left of the camera. Not smoothed, so folds show."""
    p = points[tri]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]) @ camera.axes.T
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    n = np.where(n[:, 2:] < 0, -n, n)
    shade = .3 + .7 * np.clip(n @ (np.asarray(light) / np.linalg.norm(light)), 0, 1)
    out = np.full((*hit.shape, 3), 250, np.uint8)
    out[hit >= 0] = (np.array([226, 220, 214]) * shade[hit[hit >= 0], None]).astype(np.uint8)
    return out


