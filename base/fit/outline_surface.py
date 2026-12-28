"""One closed, left/right symmetric surface fitted to outlines from any yaw and pitch at once.

The surface is a distance from a point inside the head in every direction. Neighbouring heights are tied together by a
bending penalty, so noise in the drawings does not turn into rings, as it can when each height is solved on its own.
See researches/Q7/e4 for measurements. Ears, openings and overhangs are outside what this shape can describe.

Coordinates: x sideways, y down from the crown, z towards the front. yaw 0 is the front, 90 shows the face pointing left;
pitch > 0 looks down. An outline alone does not reveal dents that no view shows in profile.
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

LEVELS, AROUND = 56, 45  # directions from crown to neck, and from the face (0) round to the back (180 degrees)


def axes(yaw, pitch):
    """Picture axes (right, down) and the axis towards the viewer."""
    t, e = np.radians([yaw, pitch])
    return (np.array([np.cos(t), 0, -np.sin(t)]), np.array([np.sin(t) * np.sin(e), np.cos(e), np.cos(t) * np.sin(e)]),
            np.array([np.sin(t) * np.cos(e), -np.sin(e), np.cos(t) * np.cos(e)]))


def outline_samples(mask, step, origin):
    """Left and right edge every `step` rows, top and bottom edge every `step` columns, relative to `origin` (x, y)."""
    ys, xs = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    out = []
    for m, span, a0, b0 in ((mask, ys, origin[0], origin[1]), (mask.T, xs, origin[1], origin[0])):
        at = np.arange(span[0] + 2, span[-1] - 1, step)
        line = m[at]
        low, high = line.argmax(1).astype(float), m.shape[1] - line[:, ::-1].argmax(1).astype(float)
        weight = []
        for edge in (low, high):  # an edge running along the scan line says little about where it is
            w = 1 / np.sqrt(1 + np.gradient(edge, step) ** 2)
            weight.append(np.where(w > .45, w, 0))
        out.append({'at': at + .5 - b0, 'low': low - a0, 'high': high - a0, 'low_weight': weight[0], 'high_weight': weight[1]})
    return out


def drawn_line(points, count=40):
    """Outline pair for `fit` from a line drawn inside a front picture, such as the cheek in front of the ear: [(half width, height)].

    Ear rows are skipped in every outline, so nothing else says how wide the head is there. This line does; it counts also
    where `skip` is True. Use it as one more picture with yaw 0."""
    x, y = np.array(points, float)[np.argsort(np.array(points)[:, 1])].T
    at = np.linspace(y[0], y[-1], count)
    wide = np.interp(at, y, x)
    line = {'at': at, 'low': -wide, 'high': wide, 'low_weight': np.ones(count), 'high_weight': np.ones(count), 'whole': True}
    nothing = {k: np.zeros(1) for k in ('at', 'low', 'high', 'low_weight', 'high_weight')}
    return [line, nothing]


class HeadSurface:
    def __init__(self, height, centre_z, centre_y=.45, up=None):
        """Without `up` the surface is cut flat at `height`. With `up`, angles from the crown (0) down to nearly pi, it closes
        below the chin and has no neck; `head_neck.py` adds that."""
        self.height, self.closed = height, up is not None
        self.centre = np.array([0, centre_y * height, centre_z])
        self.up = np.linspace(0, np.pi * .93, LEVELS) if up is None else np.asarray(up, float)
        levels = len(self.up)
        s = np.linspace(0, 1, AROUND)
        self.round = np.pi * (.55 * s + .45 * s ** 1.8)  # finer at the face
        half = self.directions(self.up, self.round)
        full = np.concatenate([half, half[:, 1:-1][:, ::-1] * [-1, 1, 1]], 1)
        self.half, self.dir, self.width = half, full.reshape(-1, 3), full.shape[1]
        ids = np.arange(levels * AROUND).reshape(levels, AROUND)
        self.source = np.concatenate([ids, ids[:, 1:-1][:, ::-1]], 1).ravel()
        k = np.arange(levels * self.width).reshape(levels, self.width)
        r = np.roll(k, -1, 1)
        self.edges = [np.concatenate(e) for e in zip(*((a.ravel(), b.ravel()) for a, b in ((k[:-1], k[1:]), (k, r), (k[:-1], r[1:]))))]
        self.limit = self.floor(self.dir)

    @staticmethod
    def directions(up, turn):
        return np.stack([np.sin(up)[:, None] * np.sin(turn), np.repeat(-np.cos(up)[:, None], len(turn), 1), np.sin(up)[:, None] * np.cos(turn)], -1)

    def floor(self, d):
        """Distance at which a direction meets the cut through the neck."""
        if self.closed:
            return np.full(d.shape[:-1], np.inf)
        return np.where(d[..., 1] > 1e-6, (self.height - self.centre[1]) / np.maximum(d[..., 1], 1e-6), np.inf)

    def ball(self, size=.42):
        return np.minimum(np.full((len(self.up), AROUND), size * self.height), self.floor(self.half))

    def points(self, r):
        r = r.ravel()[self.source]
        return self.centre + self.dir * np.minimum(r, self.limit)[:, None], r >= self.limit

    def mesh(self, r, levels=240, turns=360):
        """Smoothly refined grid of points [levels, turns] and unit normals."""
        from scipy.interpolate import RectBivariateSpline
        up, half = np.linspace(self.up[0], self.up[-1], levels), np.linspace(0, np.pi, turns // 2 + 1)
        q = RectBivariateSpline(self.up, self.round, r)(up, half)
        q = np.concatenate([q, q[:, 1:-1][:, ::-1]], 1)
        d = self.directions(up, np.arange(turns) / turns * 2 * np.pi)
        P = self.centre + d * np.minimum(q, self.floor(d))[..., None]
        n = np.cross(np.gradient(P, axis=0), np.roll(P, -1, 1) - np.roll(P, 1, 1))
        n /= np.linalg.norm(n, axis=2, keepdims=True) + 1e-9
        return P, n * np.sign((n * d).sum())


def outer_points(a, b, edges, at):
    """Smallest and largest `a` among edge points with b = at: value, edge and mix for both."""
    b0, b1 = b[edges[0]], b[edges[1]]
    low, high = np.minimum(b0, b1), np.maximum(b0, b1)
    out = np.zeros((len(at), 6))
    out[:, [0, 3]] = np.nan
    for i, v in enumerate(at):
        q = np.flatnonzero((low <= v) & (high > v))
        if len(q):
            t = (v - b0[q]) / (b1[q] - b0[q])
            x = a[edges[0][q]] * (1 - t) + a[edges[1][q]] * t
            j, k = x.argmin(), x.argmax()
            out[i] = x[j], q[j], t[j], x[k], q[k], t[k]
    return out


def _bending(s):
    """Second differences along the height and around, weighted by area. Radius units stay pixels."""
    ids = np.arange(len(s.up) * AROUND).reshape(-1, AROUND)
    h, g = np.diff(s.up), np.diff(s.round)
    near_pole = np.maximum(np.sin(s.up), .08)[:, None]
    area = np.sqrt(near_pole * np.r_[g[0], (g[:-1] + g[1:]) / 2, g[-1]][None] * (np.r_[h, h[-1]] if s.closed else h[:1])[:, None])

    def second(a, b, c, h1, h2, w):
        h1, h2 = np.broadcast_to(h1, a.shape), np.broadcast_to(h2, a.shape)
        k = 2 * w / (h1 * h2 * (h1 + h2))
        n = a.size
        return sp.csr_matrix((np.r_[(k * h2).ravel(), (-k * (h1 + h2)).ravel(), (k * h1).ravel()], (np.tile(np.arange(n), 3), np.r_[a.ravel(), b.ravel(), c.ravel()])), (n, ids.size))
    up = second(ids[:-2], ids[1:-1], ids[2:], h[:-1, None], h[1:, None], area[1:-1])
    turn = second(np.c_[ids[:, 1], ids[:, :-1]], ids, np.c_[ids[:, 1:], ids[:, -2]], np.r_[g[0], g], np.r_[g, g[-1]], area / near_pole ** 1.5)
    n = AROUND - 1
    crown = sp.csr_matrix((np.r_[np.full(n, 5.), np.full(n, -5.)], (np.tile(np.arange(n), 2), np.r_[ids[0, 1:], np.full(n, ids[0, 0])])), (n, ids.size))
    return up, turn, crown


def fit(s, r, views, outlines, smooth_up=.01, smooth_round=.02, skip=None, care=None, move=None, steps=20):
    """Fit distances `r` to `outlines` (from `outline_samples`) seen from `views` [(yaw, pitch)].

    smooth_up, smooth_round: a number or one value per direction. skip(points) -> True where the outline is not head (ears);
    an outline marked 'whole' (from `drawn_line`) is used there too.
    care(points) -> True where a sharp feature such as the nose must not be treated as an outlier.
    move: None, 'slide' (each picture may shift a little) or 'turn' (its yaw may change a little too).
    Returns r, yaws, slides and the remaining weighted error in percent of height.
    """
    percent, n, V = 100 / s.height, r.size, len(views)
    yaw, pitch = np.array(views, float).T
    first, slide, r = yaw.copy(), np.zeros((V, 2)), r.copy()
    up, turn, crown = _bending(s)
    smooth_up = np.array(np.broadcast_to(smooth_up, r.shape))
    if not s.closed:
        smooth_up[-4:] *= .1  # let the chin turn into the neck
    smooth_up = smooth_up[1:-1].ravel()
    smooth_round = np.broadcast_to(smooth_round, r.shape).ravel()
    stiff = [sp.diags(w * percent) @ D for D, w in ((up, smooth_up), (turn, smooth_round), (crown, np.ones(AROUND - 1)))]
    for _ in range(steps):
        P, cut = s.points(r)
        value, rows, cols, error, m = [], [], [], [], 0

        def put(row, col, val):
            rows.append(row), cols.append(col), value.append(val)
        for i in range(V):
            right, down, viewer = axes(yaw[i], pitch[i])
            side = np.array([np.sin(np.radians(yaw[i])), 0, np.cos(np.radians(yaw[i]))])
            flat = P @ right + slide[i, 0], P @ down + slide[i, 1]
            d_yaw = -(P @ side), (P @ right) * np.sin(np.radians(pitch[i]))
            for k, o in enumerate(outlines[i]):
                a, b, A, B = flat[k], flat[1 - k], (right, down)[k], (down, right)[k]
                found = outer_points(a, b, s.edges, o['at'])
                for c, name in ((0, 'low'), (3, 'high')):
                    x, q, t = found[:, c], found[:, c + 1].astype(int), found[:, c + 2]
                    p0, p1 = s.edges[0][q], s.edges[1][q]
                    X = P[p0] * (1 - t)[:, None] + P[p1] * t[:, None]
                    use = np.isfinite(x) & (o[name + '_weight'] > 0)
                    if skip is not None and not o.get('whole'):
                        use &= ~skip(X)
                    if k and not s.closed:
                        use &= X[:, 1] <= s.height - 1.5  # the cut through the neck is not an outline
                    j = np.flatnonzero(use)
                    d = np.nan_to_num(x - o[name]) * percent
                    trust = np.full(len(x), .8) if care is None else np.where(care(X), 4., .8)  # percent of height
                    w = o[name + '_weight'] / np.sqrt(1 + (d / trust) ** 2) * np.sqrt(60 / len(x) / V)
                    db = b[p1] - b[p0]
                    slope = np.clip(np.divide(a[p1] - a[p0], db, out=np.zeros(len(x)), where=np.abs(db) > 1e-6), -3, 3)
                    row = m + np.arange(len(j))
                    m += len(j)
                    error.append((d * w)[j])
                    for p, mix in ((p0, 1 - t), (p1, t)):
                        put(row, s.source[p[j]], (np.where(cut[p], 0, s.dir[p] @ A - slope * (s.dir[p] @ B)) * mix * percent * w)[j])
                    if move:
                        put(row, np.full(len(j), n + 3 * i + k), (percent * w)[j])
                        put(row, np.full(len(j), n + 3 * i + 1 - k), (-slope * percent * w)[j])
                    if move == 'turn':
                        at = [y[p0] * (1 - t) + y[p1] * t for y in (d_yaw[k], d_yaw[1 - k])]
                        put(row, np.full(len(j), n + 3 * i + 2), ((at[0] - slope * at[1]) * np.pi / 180 * percent * w)[j])
        N = n + 3 * V if move else n
        blocks = [sp.csr_matrix((np.concatenate(value), (np.concatenate(rows), np.concatenate(cols))), (m, N))]
        right_side = [np.concatenate(error)]
        for D in stiff:
            blocks.append(sp.hstack([D, sp.csr_matrix((D.shape[0], N - n))]))
            right_side.append(D @ r.ravel())
        if move:
            hold = np.tile([.3, .3, .35 if move == 'turn' else 1e3], V)
            blocks.append(sp.csr_matrix((hold, (np.arange(3 * V), n + np.arange(3 * V))), (3 * V, N)))
            right_side.append(hold * np.c_[slide, yaw - first].ravel())
        G, g = sp.vstack(blocks).tocsc(), np.concatenate(right_side)
        change = spsolve((G.T @ G + 1e-6 * sp.eye(N)).tocsc(), -(G.T @ g))
        step = np.clip(change[:n], -.06 * s.height, .06 * s.height)
        r = np.maximum(r + step.reshape(r.shape), .03 * s.height)
        if not s.closed:
            r[-1] = np.maximum(r[-1], s.floor(s.half[-1]))  # the neck always reaches the cut, or a gap opens under the chin
        if move:
            extra = change[n:].reshape(V, 3)
            slide += extra[:, :2]
            yaw = yaw + np.clip(extra[:, 2], -4, 4)
        if np.abs(step).mean() * percent < .004:
            break
    return r, yaw, slide, float(np.sqrt((right_side[0] ** 2).mean()))


def feature_smoothing(s, nose, amount=(.01, .02)):
    """Smoothing maps: full on skull and cheeks, 15% near the centre line of the lower face, and 20% sideways at the nose.
    `nose` is its height range as fractions of the height."""
    turn = np.degrees(s.round)[None]
    y = (.45 - .45 * np.cos(s.up))[:, None] * 1.

    def on(t):
        return 1 / (1 + np.exp(-t))
    bridge = on((y - nose[0] + .03) / .012) * on((nose[1] + .03 - y) / .012) * np.exp(-(turn / 14) ** 4)
    face = np.exp(-(turn / 22) ** 4) * on((y - .5) / .02)
    return amount[0] * (1 - .85 * np.maximum(bridge, face)), amount[1] * (1 - .8 * bridge)
