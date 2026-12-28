"""Heads, torsos and limbs from height rows of three numbers.

A row is (y, w, f, b): half width, front reach and back reach at height y.
Between rows the numbers follow a monotone curve, and every horizontal section
is a "squared ellipse" x = w*s|s|^(p-1), z = f or b * c|c|^(p-1), where p = 1 is
an ellipse and a smaller p is boxier. +z is the front.

`rows_from_views` reads the numbers straight off a front and a side outline,
because at one height those outlines *are* w, f and b. One oblique outline then
settles p. No optimizer, camera fit or training is needed. Ears, hair and other
things that stick out of the section must be skipped by height. A nose must be
skipped too: it is a narrow ridge on the centre line, and folding it into f
would push the whole face forward. It comes back as `ridge`, rows of (y, extra).
"""
import numpy as np
from scipy.interpolate import PchipInterpolator

ANGLES = np.linspace(0, 2 * np.pi, 720, endpoint=False)


def section(w, f, b, p=.82, angles=ANGLES):
    """Points of one or many sections; w, f, b broadcast against `angles`."""
    s, c = np.sin(angles), np.cos(angles)
    power = lambda v: np.sign(v) * np.abs(v) ** p
    w, f, b = (np.asarray(v, float)[..., None] for v in (w, f, b))
    # The widest point sits halfway between front and back, so a neck that is
    # wholly behind the axis (f < 0) still gives a valid section.
    mid = (f + b) / 2
    return w * power(s), mid + (f - mid) * power(c)


def sample(rows, y):
    """w, f, b at heights y."""
    rows = np.asarray(rows, float)
    if rows.ndim != 2 or rows.shape[1] != 4 or len(rows) < 2 or not np.isfinite(rows).all():
        raise ValueError('rows must be finite (y, w, f, b) records')
    rows = rows[np.argsort(rows[:, 0])]
    if (np.diff(rows[:, 0]) <= 0).any() or (rows[:, 1] < 0).any() or (rows[:, 2] < rows[:, 3]).any():
        raise ValueError('heights must differ, w >= 0 and f >= b')
    return PchipInterpolator(rows[:, 0], rows[:, 1:])(np.clip(y, rows[0, 0], rows[-1, 0])).T


def ridge_at(ridge, y):
    if ridge is None or not len(ridge):
        return np.zeros(len(y))
    ridge = np.asarray(ridge, float)
    ridge = ridge[np.argsort(ridge[:, 0])]
    return np.interp(y, ridge[:, 0], ridge[:, 1], left=0, right=0)


def extents(rows, y, yaw, p=.82, ridge=None):
    """Left and right outline at heights y from a level orthographic camera.

    `yaw` in degrees: 0 sees the front, 90 sees the side with the front at the left.
    """
    w, f, b = sample(rows, y)
    x, z = section(w, f, b, p)
    x = np.column_stack([x, np.zeros(len(x))])
    z = np.column_stack([z, f + ridge_at(ridge, y)])
    t = np.radians(yaw)
    u = x * np.cos(t) - z * np.sin(t)
    return u.min(1), u.max(1)


def mask_extents(mask, y):
    """Outermost left/right pixel edges per image row; NaN where the row is empty."""
    r = np.clip(np.asarray(y, int), 0, len(mask) - 1)
    m = np.asarray(mask, bool)[r]
    left = np.where(m.any(1), m.argmax(1), np.nan)
    right = np.where(m.any(1), m.shape[1] - m[:, ::-1].argmax(1), np.nan)
    return left, right


def _thin(y, values, tolerance):
    """Fewest rows whose monotone curve stays within `tolerance` of every sample."""
    keep = [0, len(y) - 1]
    while len(keep) < len(y):
        error = np.abs(PchipInterpolator(y[keep], values[keep])(y) - values).max(1)
        if error.max() <= tolerance:
            break
        keep = sorted(keep + [int(error.argmax())])
    return keep


def rows_from_views(front, side, skip_width=(), skip_front=(), tolerance=2.0, axis=None):
    """Rows and ridge, in pixels, from a front mask and a side mask facing image left.

    Both masks must share scale and row 0. `skip_width` lists (y0, y1) ranges
    where the front outline is not the section (ears), `skip_front` ranges where
    the side outline is a narrow ridge (nose to upper lip). Both are bridged.
    `axis` is the side-view column used as z = 0; default is the middle of the
    widest row.
    """
    y = np.flatnonzero(np.asarray(front).any(1) & np.asarray(side).any(1)).astype(float)
    (fl, fr), (sl, sr) = mask_extents(front, y), mask_extents(side, y)

    def bridge(values, ranges):
        good = ~np.any([(y >= a) & (y <= b) for a, b in ranges] or [np.zeros(len(y), bool)], axis=0)
        return PchipInterpolator(y[good], values[good])(y)
    if axis is None:
        k = int(np.argmax(sr - sl))
        axis = (sl[k] + sr[k]) / 2
    f = bridge(axis - sl, skip_front)
    values = np.stack([bridge((fr - fl) / 2, skip_width), f, axis - sr], 1)
    keep = _thin(y, values, tolerance)
    extra = np.maximum(axis - sl - f, 0)
    return np.column_stack([y[keep], values[keep]]), np.column_stack([y, extra])[extra > 0]


def squareness(rows, oblique, yaw, ridge=None, choices=np.arange(.6, 1.21, .02)):
    """Best p for one oblique mask, allowing a free sideways shift. Returns p and mean error in px."""
    y = np.flatnonzero(np.asarray(oblique).any(1)).astype(float)
    y = y[(y >= np.min(np.asarray(rows)[:, 0])) & (y <= np.max(np.asarray(rows)[:, 0]))]
    left, right = mask_extents(oblique, y)

    def error(p):
        a, b = extents(rows, y, yaw, p, ridge)
        d = np.r_[a - left, b - right]
        return float(np.abs(d - np.median(d)).mean())
    errors = [error(p) for p in choices]
    k = int(np.argmin(errors))
    return round(float(choices[k]), 3), errors[k]


def loft(rows, p=.82, levels=40, around=48, ridge=None, ridge_width=.12):
    """Closed quad/triangle mesh: vertices (x, y, z) and faces, outward for y up.

    Image rows grow downwards, so negate y before lofting pixels. The ridge
    fades out over `ridge_width` half widths from the centre line.
    """
    ys = np.asarray(rows, float)[:, 0]
    y = np.linspace(ys.min(), ys.max(), levels)
    w, f, b = sample(rows, y)
    angle = np.arange(around) / around * 2 * np.pi
    x, z = section(w, f, b, p, angle)
    z += ridge_at(ridge, y)[:, None] * np.exp(-(x / np.maximum(w * ridge_width, 1e-9)[:, None]) ** 2) * (np.cos(angle) > 0)
    ring = np.stack([x, np.repeat(y[:, None], around, 1), z], -1).reshape(-1, 3)
    j = np.arange(around)
    k = (j + 1) % around
    faces = [[i * around + a, i * around + b, (i + 1) * around + b, (i + 1) * around + a]
             for i in range(levels - 1) for a, b in zip(j, k)]
    lo, hi = len(ring), len(ring) + 1
    top = (levels - 1) * around
    faces += [[lo, b, a] for a, b in zip(j, k)] + [[hi, top + a, top + b] for a, b in zip(j, k)]
    ends = [ring[:around].mean(0), ring[top:].mean(0)]
    return np.vstack([ring, ends]), [[int(v) for v in f] for f in faces]
