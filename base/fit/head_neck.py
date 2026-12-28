"""A head that was computed from outlines, joined to its neck.

A head surface that is one distance per direction cannot hold a neck: the underside of the jaw and the neck wall run almost
along those directions, so they fold. Here the head closes under the jaw, the neck is a leaning tube, and both are joined
along one ordered loop with a rounded transition. See researches/Q2/e15 for measurements.

Coordinates as in outline_surface.py: x sideways, y down from the crown, z towards the front.
"""
import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

from outline_surface import HeadSurface, axes, outer_points, outline_samples


def closed_surface(height, centre_z, rows=64):
    """Head surface that closes below the chin, with finer rows on the lower face."""
    t = np.linspace(0, 1, rows)
    turn = np.interp(t, [0, .42, .86, 1], [0, .5, .86, .985])  # share of the way from crown to straight down
    return HeadSurface(height, centre_z, up=np.pi * gaussian_filter1d(turn, 2, mode='nearest'))


class Neck:
    """Leaning elliptic tube. q = axis z, half width and half depth, each as value at row `mid`, slope and, if given, bow."""

    def __init__(self, q, mid, height):
        self.q, self.mid, self.height = np.asarray(q, float), mid, height

    def at(self, y):
        t = (np.asarray(y, float) - self.mid) / self.height
        c, dc, a, da, b, db = self.q[:6]
        bend = np.minimum(np.abs(t), .2) ** 2  # no wilder than what the visible rows can show
        c2, a2, b2 = self.q[6:] if len(self.q) > 6 else (0, 0, 0)
        return c + dc * t + c2 * bend, np.maximum(a + da * t + a2 * bend, 1), np.maximum(b + db * t + b2 * bend, 1)

    def edges(self, y, yaw):
        """Left and right outline in a level picture."""
        c, a, b = self.at(y)
        s, k = np.sin(np.radians(yaw)), np.cos(np.radians(yaw))
        half = np.sqrt((a * k) ** 2 + (b * s) ** 2)
        return -c * s - half, -c * s + half

    def inside(self, P):
        """0 on the wall, negative inside; 1 is one radius outside."""
        c, a, b = self.at(P[..., 1])
        return np.hypot(P[..., 0] / a, (P[..., 2] - c) / b) - 1

    def wall(self, y, turn):
        c, a, b = self.at(y)
        return np.stack([a * np.sin(turn), np.broadcast_to(y, np.broadcast(a, turn).shape), c + b * np.cos(turn)], -1)


def row_edges(mask, slide):
    L = np.where(mask.any(1), mask.argmax(1), np.nan)
    R = np.where(mask.any(1), mask.shape[1] - mask[:, ::-1].argmax(1), np.nan)
    return L + slide, R + slide


def before_collar(e, y, height):
    """True down to the row where an outline [left, right] steps outwards. A leaning neck may move outwards by a third of the way
    down; a collar or a shoulder moves faster."""
    out = np.stack([-e[0], e[1]]) - .35 * y
    finite = np.isfinite(out)
    widened = finite & (out >= np.fmin.accumulate(out, axis=1) + .008 * height)
    # A sustained garment can eventually fall inside the running threshold
    # again. Never resume the neck profile after the first outward step.
    return finite & ~np.logical_or.accumulate(widened, axis=1)


def read_neck(masks, yaws, slides, chin, front, back, height, near=.012, collars=False):
    """Fit the tube to level pictures. `slides` move a picture so that the turning axis is at 0. `front` and `back` are the last
    rows that show the neck and not a collar or shoulder, below the chin and at the nape; collars usually lean. On the side of the
    face only rows below `chin` count, elsewhere the search starts at the lowest rows and grows up while the outline stays on the tube.
    With `collars` every outline is also followed down only until it steps outwards, whatever the two rows say, and the tube is
    kept from widening much; use it when a collar begins right below the chin."""
    if len(masks) == 0 or len(masks) != len(yaws) or len(masks) != len(slides):
        raise ValueError('neck fitting needs a nonempty matching set of masks, angles and slides')
    if not np.isfinite([chin, front, back, height]).all() or height <= 0:
        raise ValueError('neck fitting needs finite neck rows and a positive head height')
    if np.shape(yaws) != (len(masks),) or np.shape(slides) != (len(masks),) or not np.isfinite(yaws).all() or not np.isfinite(slides).all():
        raise ValueError('neck fitting needs finite angles and slides')
    first, stop = int(min(front, back) - .2 * height), int(max(front, back))
    if first < 0 or stop - first < 2 or any(np.ndim(m) != 2 or m.shape[0] < stop or m.shape[1] == 0 for m in masks):
        raise ValueError('neck fitting needs at least two visible rows within every input mask; check the neck crop')
    y = np.arange(first, stop) + .5
    seen = [np.array([e[int(y[0]):int(y[0]) + len(y)] for e in row_edges(m, s)]) for m, s in zip(masks, slides)]
    allowed, weight = [], []
    for e, yaw in zip(seen, yaws):
        s = np.sin(np.radians(yaw))
        face = [s > .25, s < -.25]  # is the left / right edge on the side of the face?
        ok = np.array([(y > chin) & (y < front) if f else y < back for f in face])
        if collars:
            ok &= before_collar(e, y, height)
        allowed.append(ok & np.isfinite(e) & (np.abs(np.gradient(np.nan_to_num(e), axis=1)) < .6))
        weight.append(np.array([[3. if f else 1.] for f in face]))  # few rows show the throat
    if collars:
        # Seed at the last *usable* neck row, not the bottom of the garment.
        last_usable = [np.max(np.where(a, y, -np.inf), axis=1, keepdims=True) for a in allowed]
        start = [np.where([[s > .25], [s < -.25]], True, y > end - .05 * height)
                 for s, end in zip(np.sin(np.radians(yaws)), last_usable)]
    else:
        start = [np.where([[s > .25], [s < -.25]], True, y > back - .05 * height) for s in np.sin(np.radians(yaws))]
    use = [a & b for a, b in zip(allowed, start)]
    level = min(front, back)
    flat = np.abs(np.sin(np.radians(yaws))) < .25
    if collars:
        widths = []
        for e, f, valid in zip(seen, flat, allowed):
            if not f:
                continue
            # Both frontal edges must still be bare neck, not a garment.
            rows = np.flatnonzero(valid.all(0) & (e[1] > e[0]))
            if len(rows):
                i = rows[np.argmin(np.abs(y[rows] - level + 3))]
                widths.append((e[1, i] - e[0, i]) / 2)
    else:
        widths = [np.diff(e[:, np.argmin(np.abs(y - level + 3))])[0] / 2 for e, f in zip(seen, flat) if f]
    widths = [w for w in widths if np.isfinite(w) and w > 0]
    if not widths:
        if collars:
            raise ValueError('no usable frontal neck width before the collar')
        raise ValueError('neck fitting needs a visible frontal or rear neck width; provide a level view showing the neck')
    width = np.median(widths)
    q = np.array([-.05 * height, 0, width, 0, width * 1.1, 0])

    stiff = 5. if collars else .6

    def off(q):
        n = Neck(q, level, height)
        return np.concatenate([((np.array(n.edges(y, t)) - e) * w)[u] for t, e, u, w in zip(yaws, seen, use, weight)]) / height * 100
    for step in range(8):
        used = sum(u.sum() for u in use)
        if not used:
            raise ValueError('neck fitting has no usable outline rows; check the neck marks and masks')
        size = np.sqrt(used)
        q = least_squares(lambda q: np.r_[off(q) * 5 / size, .05 * q[1] / height * 5, stiff * q[3] / height * 5, max(stiff, 1.) * q[5] / height * 5], q, loss='soft_l1', f_scale=.3).x
        n = Neck(q, level, height)
        for k, (t, e) in enumerate(zip(yaws, seen)):
            close = np.abs(np.array(n.edges(y, t)) - e) < near * height * (2.5 if step < 2 else 1)
            if collars:
                close |= y > last_usable[k] - .02 * height
                # Grow upward only within contiguous accepted evidence. Rows
                # excluded below a collar neither seed nor interrupt the run.
                grown = np.zeros_like(close, bool)
                for side_no, valid in enumerate(allowed[k]):
                    rows = np.flatnonzero(valid)
                    if len(rows):
                        end = rows[-1] + 1
                        grown[side_no, :end] = np.logical_and.accumulate(
                            (close[side_no, :end] & valid[:end])[::-1])[::-1]
            else:
                close |= y > back - .02 * height
                grown = np.cumprod(close[:, ::-1], 1)[:, ::-1].astype(bool)
            use[k] = allowed[k] & (grown | (weight[k] > 1))
    used = sum(u.sum() for u in use)
    if not used:
        raise ValueError('neck fitting has no usable outline rows; check the neck marks and masks')
    return Neck(q, level, height), {'rows used': int(used), 'mean error, % of height': round(float(np.abs(off(q)).mean()), 2)}


def head_samples(mask, yaw, slide, neck, chin, step, near=.015):
    """Outline samples of the head alone: nothing below the chin, and nothing that lies on the neck."""
    first = mask & (np.cumsum(~mask & (np.cumsum(mask, 0) > 0), 0) == 0)  # each column down to its first gap: the jaw, not the shoulder
    rows = outline_samples(mask[:int(chin) + 1], step, (-slide, 0))[0]
    columns = outline_samples(first, step, (-slide, 0))[1]
    H = neck.height
    L, R = neck.edges(rows['at'], yaw)
    deep = rows['at'] > .72 * H
    rows['low_weight'] = np.where(deep & (rows['low'] > L - near * H), 0, rows['low_weight'])
    rows['high_weight'] = np.where(deep & (rows['high'] < R + near * H), 0, rows['high_weight'])
    y = np.minimum(columns['high'], neck.mid)
    L, R = neck.edges(y, yaw)
    on_neck = (columns['at'] > L - near * H) & (columns['at'] < R + near * H)
    columns['high_weight'] = np.where(on_neck | (columns['high'] > chin + .01 * H), 0, columns['high_weight'])
    return [rows, columns]


def _along(P):
    d = np.linalg.norm(np.diff(P, axis=0), axis=1)
    return np.r_[0, np.cumsum(d)]


class JoinedHead:
    """Head distances `r` on a closed `s`, a `neck`, and the level `foot` of the flat cut. `round_by` is the reach of the
    rounded transition under the chin and at the nape, in shares of the height."""

    def __init__(self, s, r, neck, foot, round_by=(.035, .10)):
        self.s, self.r, self.neck, self.foot, self.round_by = s, r, neck, foot, round_by
        self.height = s.height

    def root(self, turns):
        """Per direction around the head: angle from the crown at which the surface meets the neck, and the angle on the neck."""
        up = np.linspace(np.pi * .5, self.s.up[-1], 500)
        half = np.linspace(0, np.pi, turns // 2 + 1)
        q = RectBivariateSpline(self.s.up, self.s.round, self.r)(up, half)
        P = self.s.centre + self.s.directions(up, half) * q[..., None]
        f = self.neck.inside(P)
        at = np.empty(len(half))
        for j in range(len(half)):
            k = np.flatnonzero((f[:-1, j] > 0) & (f[1:, j] <= 0))
            if not len(k):
                raise ValueError(f'the head does not meet the neck at {np.degrees(half[j]):.0f} degrees')
            k = k[-1] if f[-1, j] <= 0 else k[0]
            at[j] = up[k] + (up[k + 1] - up[k]) * f[k, j] / (f[k, j] - f[k + 1, j])
        return half, at

    @staticmethod
    def parts(levels, share=(.70, .14, .16)):
        """Number of rows for head, transition and neck."""
        n_head, n_neck = int(round(levels * share[0])), max(int(round(levels * share[2])), 2)
        return n_head, levels - n_head - n_neck, n_neck

    def texture_place(self, row, turn, levels, painted):
        """Where a point of a mesh with `levels` rows lies in a picture that was painted on a grid of `painted` = (rows, columns)
        with the first column repeated at the end. Rounding splits head, transition and neck at another share in every grid."""
        def ends(n):
            head, middle, _ = self.parts(n)
            return [0, head - 1, head + middle, n - 1]
        v = np.interp(row, ends(levels), ends(painted[0]))
        return np.stack(np.broadcast_arrays((np.asarray(turn) * painted[1] + .5) / (painted[1] + 1), (v + .5) / painted[0]), -1)

    def mesh(self, levels=240, turns=360):
        """Grid of points [levels, turns] and unit normals. The rows follow the jaw line: head, transition, neck."""
        half, at = self.root(turns)
        at = gaussian_filter1d(at, turns / 120, mode='mirror')
        n_head, n_round, n_neck = self.parts(levels)
        spline = RectBivariateSpline(self.s.up, self.s.round, self.r)
        self.neck_row = n_head + n_round // 3
        out = np.empty((levels, len(half), 3))
        ends = []  # every column down to the neck, with its length
        for j, turn in enumerate(half):
            fine = np.linspace(0, at[j], 600)
            d = self.s.directions(fine, np.array([turn]))[:, 0]
            P = self.s.centre + d * spline(fine, [turn])
            ends.append((P, _along(P)))
        R = np.array([p[-1] for p, _ in ends])
        c, a, b = self.neck.at(R[:, 1])
        round_neck = np.unwrap(np.arctan2(R[:, 0] / a, (R[:, 2] - c) / b))  # angle on the tube
        round_neck[0], round_neck[-1] = 0, np.pi
        for j, (P, l) in enumerate(ends):
            reach = self.height * np.interp(half[j], [np.pi * .4, np.pi * .8], self.round_by)
            back = min(reach, .3 * l[-1])
            cut = l[-1] - back
            # rows: as the crown grid above the cheek, then squeezed towards the jaw line
            t = np.linspace(0, 1, n_head)
            t = cut * (t + .12 * np.sin(np.pi * t) * t)
            out[:n_head, j] = np.stack([np.interp(t, l, P[:, k]) for k in range(3)], 1)
            room = self.foot - R[j, 1]
            down = min(reach, .6 * max(room, 1e-3))
            y0 = R[j, 1] + down
            start = out[n_head - 1, j]
            slope = np.array([np.interp(cut, l, P[:, k]) - np.interp(cut - .3 * back, l, P[:, k]) for k in range(3)])
            slope /= np.linalg.norm(slope) + 1e-9
            stop = self.neck.wall(np.array(y0), np.array(round_neck[j]))
            lower = self.neck.wall(np.array(y0 + 1), np.array(round_neck[j])) - stop
            lower /= np.linalg.norm(lower)
            size = np.linalg.norm(stop - start)
            u = np.linspace(0, 1, n_round + 2)[1:-1, None]
            p1, p2 = start + slope * size * .45, stop - lower * size * .45
            out[n_head:n_head + n_round, j] = (1 - u) ** 3 * start + 3 * u * (1 - u) ** 2 * p1 + 3 * u ** 2 * (1 - u) * p2 + u ** 3 * stop
            y = np.linspace(y0, self.foot, n_neck)
            out[-n_neck:, j] = self.neck.wall(y, np.full(n_neck, round_neck[j]))
        full = np.concatenate([out, out[:, 1:-1][:, ::-1] * [-1, 1, 1]], 1)
        n = np.cross(np.gradient(full, axis=0), np.roll(full, -1, 1) - np.roll(full, 1, 1))
        n /= np.linalg.norm(n, axis=2, keepdims=True) + 1e-9
        n *= np.sign((n[1:n_head] * (full[1:n_head] - self.s.centre)).sum())
        n[0] = [0, -1, 0]
        return full, n


def outline(grid, y, yaw):
    """Left and right edge of a grid of points [levels, turns, 3] at rows y in a level picture."""
    levels, turns = grid.shape[:2]
    k = np.arange(levels * turns).reshape(levels, turns)
    edges = np.concatenate([k[:-1].ravel(), k.ravel()]), np.concatenate([k[1:].ravel(), np.roll(k, -1, 1).ravel()])
    P = grid.reshape(-1, 3)
    found = outer_points(P @ axes(yaw, 0)[0], P[:, 1], edges, y)
    return found[:, 0], found[:, 3]


def settle(model, masks, yaws, slides, front, back, views=16, collars=False):
    """Correct neck and transition together against the rows from the lower jaw down, where neither part was fitted alone."""
    H = model.height
    y = np.arange(.82 * H, max(front, back), H / 90)
    pick = np.unique(np.linspace(0, len(masks) - 1, views).astype(int))
    data = []
    for k in pick:
        s = np.sin(np.radians(yaws[k]))
        e = np.array([np.interp(y, np.arange(len(masks[k])) + .5, v) for v in row_edges(masks[k], slides[k])])
        ok = np.array([y < (front if side else back) for side in (s > .25, s < -.25)]) & np.isfinite(e)
        data.append((yaws[k], e, ok & before_collar(e, y, H) if collars else ok))
    if not any(u.any() for _, _, u in data):
        raise ValueError('no usable head-neck transition observations')
    stiff = .5 if collars else .05
    first, size = np.r_[model.neck.q[:6], 0, 0, 0, np.array(model.round_by) * 1000], H / 100

    def changed(p):
        return JoinedHead(model.s, model.r, Neck(p[:9], model.neck.mid, H), model.foot, tuple(np.clip(p[9:], 10, 160) / 1000))

    def off(p):
        try:
            grid = changed(p).mesh(72, 72)[0]
        except ValueError:
            return np.full(sum(u.sum() for _, _, u in data) + len(p), 10.)
        d = [np.clip(np.nan_to_num(np.array(outline(grid, y, t)) - e) / size, -8, 8)[u] for t, e, u in data]
        return np.r_[np.concatenate(d) / np.sqrt(sum(map(len, d))) * 10, (p - first) / size * np.r_[.1, .03, .1, stiff, .1, stiff, .005, .005, .005, .005, .005]]
    found = least_squares(off, first, loss='soft_l1', f_scale=1., diff_step=.02, x_scale=np.r_[np.tile([size, 5 * size], 3), np.full(3, 50 * size), 20, 20], max_nfev=12)
    return changed(found.x) if found.cost < .5 * (off(first) ** 2).sum() else model
