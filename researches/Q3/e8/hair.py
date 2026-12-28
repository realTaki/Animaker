"""The arms of Q3/e8 as lists of named pieces (points, triangles), all laid on one common outer shape."""
import importlib.util
import json
import subprocess
import sys

import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import CubicSpline
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from scene import CHIN, FITTED, PLACE, ROOT, SCALE, Shape, head, join, panels, raster, to_panel, unit, vertex_normals

HERE = ROOT / 'researches/Q3/e8'
TO = 1 / CHIN  # the lofting operators expect a head about one unit high


def node(job):
    r = subprocess.run(['node', str(HERE / 'arms.mjs')], input=json.dumps(job), capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def along(points, n):
    """Even spacing on a smooth curve through hand-picked points."""
    p = np.asarray(points, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1) ** .7)]
    q = CubicSpline(s, p)(np.linspace(0, s[-1], 200))
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    return np.stack([np.interp(np.linspace(0, s[-1], n), s, q[:, k]) for k in range(p.shape[1])], 1)


# --- shared by every arm --------------------------------------------------------

def liner(gap=5., name='Willow'):
    """Hair-coloured cap close to the skull, so that no scalp shows between pieces. Open over the face and ears."""
    v, t, _ = head(name)
    n = vertex_normals(v, t)
    n *= np.sign((n * (v - [0, 120, 0])).sum(1))[:, None]
    a = np.degrees(np.abs(np.arctan2(v[:, 0], v[:, 2])))
    low = np.interp(a, [0, 45, 75, 100, 125, 180], [45, 60, 105, 165, 255, 265])
    return v + n * gap, t[(v[t][..., 1] < low[t]).all(1)]


def cowlick():
    """The curl on the crown, traced once on the front panel; the same solid in every arm."""
    a = along([(-20, -44), (-36, -80), (-22, -108), (10, -124), (45, -120), (74, -98)], 9)
    b = along([(-2, -36), (-4, -66), (6, -90), (28, -108), (52, -111), (74, -98)], 9)
    rows = [[[*p, 18 - .25 * p[0]], [*q, 18 - .25 * q[0]]] for p, q in zip(a, b)]
    return solid([(rows, [0, 0, 1], .05)])[0]


def solid(locks, samples=34, around=8):
    """Closed lofted pieces from pairs of rails, by base/neutral-study/swept-ribbon.mjs."""
    made = node({'rails': [{'rows': (np.asarray(r) * TO).tolist(), 'normal': list(map(float, n)), 'options': {'depth': d, 'samples': samples, 'around': around}} for r, n, d in locks]})
    return [(np.array(m['v']) / TO, np.array(m['t'])) for m in made['rails']]


# --- arm 1: sheet ------------------------------------------------------------------

def grid(shape, a, y, lift):
    """Rows of points at angles a (one row per height) lifted off the common shape."""
    p = shape.at(a, y[:, None]) + shape.normal(a, y[:, None]) * lift[..., None]
    n, m = p.shape[:2]
    i, j = np.meshgrid(np.arange(n - 1), np.arange(m - 1), indexing='ij')
    k = i * m + j
    return p.reshape(-1, 3), np.concatenate([np.stack([k, k + 1, k + m + 1], -1), np.stack([k, k + m + 1, k + m], -1)]).reshape(-1, 3)


def inside_drawing(p, a):
    """Signed distance (panel pixels) to the drawn hair, read from the fitted panel that each point faces."""
    side = np.round(np.degrees(a) / 90).astype(int) % 4 * 90
    chin = (p[:, 1] > 285) & (p[:, 2] > -30)
    side[chin] = 0  # below the chin the profiles show clothes here
    temple = (side == 0) & ~chin & (np.abs(p[:, 0]) > 107)  # wider than the drawn fringe: the profile decides too
    out = np.full(len(p), np.inf)
    for label in FITTED:
        h = panels()[label]['hair'].copy()
        if label != 0:  # clothes hide what is behind them: no reason to cut there
            low = int(to_panel(label, 0, 285)[1])
            h[low:] |= panels()[label]['body'][low:]
        h = np.pad(h, ((0, 120), (0, 0)))
        d = ndi.gaussian_filter(ndi.distance_transform_edt(h) - ndi.distance_transform_edt(~h), 1.2)
        on, t = (side == label) | temple & (label == (90 if label < 180 else 270)) & ((p[:, 0] > 0) == (label < 180)), np.radians(label)
        x, y = to_panel(label, p[on, 0] * np.cos(t) - p[on, 2] * np.sin(t), p[on, 1])
        out[on] = np.minimum(out[on], ndi.map_coordinates(d, [y, x], order=1, mode='nearest'))
    return out


def clip(v, t, f):
    """Keep the part of a mesh where f >= 0, cutting triangles along the zero line."""
    new, points, made = [], list(v), {}

    def cut(a, b):
        key = (min(a, b), max(a, b))
        if key not in made:
            k = f[a] / (f[a] - f[b])
            made[key] = len(points)
            points.append(v[a] + k * (v[b] - v[a]))
        return made[key]
    for tri in t:
        ring = []
        for a, b in zip(tri, np.roll(tri, -1)):
            if f[a] >= 0:
                ring.append(a)
            if (f[a] >= 0) != (f[b] >= 0):
                ring.append(cut(a, b))
        new += [(ring[0], ring[i], ring[i + 1]) for i in range(1, len(ring) - 1)]
    new = np.array(new)
    n = len(points)
    _, part = connected_components(coo_matrix((np.ones(2 * len(new)), (np.r_[new[:, 0], new[:, 1]], np.r_[new[:, 1], new[:, 2]])), (n, n)))
    size = np.bincount(part[new[:, 0]])
    new = new[size[part[new[:, 0]]] > .02 * len(new)]  # no stray crumbs
    used, back = np.unique(new, return_inverse=True)
    return np.array(points)[used], back.reshape(-1, 3)


def sheet(shape, cut=True):
    """Puffy shell with a cut-out face opening, and two long sheets over the 26 chains, as in the rejected build."""
    down = lambda a, b, n: a + (b - a) * np.linspace(0, 1, n) ** 1.5
    y = down(shape.top, 215., 47)
    a = np.radians(np.linspace(-122, 122, 119))[None] * np.ones((len(y), 1))
    pieces = [('shell', *grid(shape, a, y, np.interp(np.abs(np.degrees(a)), [0, 88, 108], [-3., -3, -13]) - 10 * np.clip((y[:, None] - 120) / 50, 0, 1) * (np.abs(a) > .9)))]
    for name, lift in (('long outer', -3.), ('long inner', -19.)):
        y = down(shape.top, 500., 56)
        start = np.interp(y, [0, 120, 180, 260, 350, 440], [104, 98, 72, 50, 30, 22])[:, None]
        u = np.linspace(0, 1, 97)[None]
        a = np.radians(start + u * (360 - 2 * start))
        g = np.clip((y[:, None] - 60) / 420, 0, 1)
        ripple = 6 * np.clip(g / .3, 0, 1) * np.cos(u * 34 + 2.2 * np.sin(g * 7)) + 8 * np.clip(g / .55, 0, 1) * (np.sin(g * 16 + np.abs(2 * u - 1) * 1.6 + 1.1 * np.sin(u * 21 + 1)) - .6)
        pieces.append((name, *grid(shape, a, y, lift + ripple * np.clip((y[:, None] + 20) / 60, 0, 1))))
    if cut:
        out = []
        for name, v, t in pieces:
            n = vertex_normals(v, t)
            n *= np.sign((n * (v - [0, 120, -30])).sum(1))[:, None]
            f = np.where(v[:, 1] < 0, 9., inside_drawing(v, np.arctan2(n[:, 0], n[:, 2])))
            out.append((name, *clip(v, t, f)))
        pieces = out
    return pieces


# --- arm 2: separate locks -----------------------------------------------------------

def traced():
    return json.loads((HERE / 'locks.json').read_text())


def rails(shape, lock, n=30, name='Willow'):
    """Two traced rails, in 3D. Every rail starts at the whorl on the crown and runs down the common shape to its first
    traced point. `lift` is the depth below that shape, or [root, tip]. Panel 'xyz' holds points read off two panels."""
    out = []
    lift = np.broadcast_to(lock['lift'], 2)
    for side in 'ab':
        p = along(lock[side], 40)
        if lock['panel'] == 'xyz':
            v = p
        else:
            y = p[:, 1] + (84 - PLACE[lock['panel']][1]) / SCALE  # traced on a grid that had every crown at row 84
            a = shape.angle(lock['panel'], p[:, 0], y)
            if lock['group'] in ('fringe', 'side', 'back'):
                top = np.linspace(shape.top, y[0], 12)[:-1]
                y, a = np.r_[top, y], np.r_[np.full(11, a[0]), a]
            k = np.linspace(0, 1, len(y))
            depth = np.interp(k, [0, .12, .35, 1], [-16, lift[0], lift[0], lift[1]])
            v = shape.at(a, y) + shape.normal(a, y) * depth[:, None]
            t, at = np.radians(lock['panel']), slice(-len(p), None)  # exactly over the traced line in its own panel
            u = v[at, 0] * np.cos(t) - v[at, 2] * np.sin(t)
            v[at] += (p[:, :1] - u[:, None]) * [np.cos(t), 0, -np.sin(t)] * np.clip(np.arange(len(p)) / 5, 0, 1)[:, None]
            if lock['group'] == 'front':  # comes from behind the ear and passes over the shoulder
                fall = np.clip((v[:, 1] - 250) / 140, 0, 1)
                v[:, 2] = -45 + (v[:, 2] + 45) * .8 * fall * fall * (3 - 2 * fall)
        out.append(clear_head(even(v, n), name=name))
    out = np.stack(out, 1)
    middle = out.mean(1)
    return out, unit(middle[2:3] - [0, 120, -30])[0]


def clear_head(v, gap=9., name='Willow'):
    """Push points out of the skull, level and away from its axis."""
    q, _, _ = head(name)
    q = q.reshape(240, 360, 3)
    r = np.abs(q[:, 0, 1][:, None] - v[:, 1]).argmin(0)
    out = v.copy()
    for i, k in enumerate(r):
        if v[i, 1] > 300:
            continue
        c = np.array([0, q[k, :, 2].mean()])
        ring, d = q[k][:, [0, 2]] - c, v[i, [0, 2]] - c
        j = np.argmin(np.abs(np.angle(np.exp(1j * (np.arctan2(ring[:, 0], ring[:, 1]) - np.arctan2(d[0], d[1]))))))
        far = np.linalg.norm(ring[j]) + gap
        if np.linalg.norm(d) < far:
            level = q[k][np.sign(q[k][:, 0]) == np.sign(v[i, 0])]
            if abs(d[0]) > 60 and level[:, 2].min() < v[i, 2] < level[:, 2].max():  # beside the head: only sideways
                out[i, 0] = np.sign(d[0]) * (np.abs(level[np.abs(level[:, 2] - v[i, 2]).argmin(), 0]) + gap)
            else:
                out[i, [0, 2]] = c + d / max(np.linalg.norm(d), 1e-6) * far
    return out


def even(v, n):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(v, axis=0), axis=1))]
    v = np.stack([np.interp(np.linspace(0, s[-1], 160), s, v[:, k]) for k in range(3)], 1)
    v[1:-1] = ndi.gaussian_filter1d(v, 1.5, axis=0, mode='nearest')[1:-1]
    return v[np.round(np.linspace(0, 159, n)).astype(int)]


def locks(shape, chosen=None, depth=.036):
    ls = traced()
    ls = ls if chosen is None else [ls[i] for i in chosen]
    made = solid([(*rails(shape, l), depth) for l in ls])
    return [(l['name'], *m) for l, m in zip(ls, made)]


def layout():
    """hair-layout.mjs as it comes, with layers sized for this head and nothing moved by hand."""
    v, _, _ = head()
    skull = v[v[:, 1] < 200]
    lo, hi = skull.min(0), skull.max(0)
    centre, radii = np.array([0, 118, (lo[2] + hi[2]) / 2]) * TO, np.array([hi[0], 118, (hi[2] - lo[2]) / 2]) * TO
    layer = lambda name, count, a, b, crown, length, width, lift: {'name': name, 'count': count, 'from': a, 'to': b, 'crown': crown, 'length': length, 'width': width, 'thickness': .07, 'lift': lift}
    job = {'center': [centre[0], -centre[1], centre[2]], 'radii': radii.tolist(), 'layers': [
        layer('back under', 9, 95, 265, 20, 1.75, .17, .06), layer('back over', 9, 95, 265, 14, 1.85, .16, .14),
        layer('side', 4, 60, 100, 14, 1.1, .11, .12), layer('side r', 4, 260, 300, 14, 1.1, .11, .12), layer('fringe', 7, -58, 58, 16, .62, .12, .10)]}
    return [(m['name'], np.array(m['v']) * [1, -1, 1] / TO, np.array(m['t'])) for m in node({'layout': job})['layout']]


# --- arm 3: the solver of Q3/e4 --------------------------------------------------------

def solver(size=128):
    """compositional_hair.py, unchanged, on the four fitted masks. It wants a closed face opening: a bar closes the neck."""
    spec = importlib.util.spec_from_file_location('q3e4', ROOT / 'researches/Q3/e4/compositional_hair.py')
    e4 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(e4)
    scale, target, masks = size / 620, np.array([0, 0, -225.]), []
    for label in FITTED:
        h = panels()[label]['hair'].copy()
        if label == 0:
            x = np.flatnonzero(h.any(0))
            h[-6:, x[0]:x[-1]] = True
        g = (np.arange(size) + .5 - size / 2) / scale
        x, y = to_panel(label, g[None], g[:, None] + 225)
        masks.append(ndi.map_coordinates(h.astype(float), np.broadcast_arrays(y, x), order=1) > .5)
    r = e4.fit_hair_arm(masks, list(FITTED), target, scale, size=size)
    parts = [('shell', r['parts_tris']['cranial_shell']), ('lining', r['parts_tris']['nape_inner_lining'])] + [(f'lock {i + 1}', t) for i, t in enumerate(r['parts_tris']['locks'])]
    out = []
    for name, t in parts:
        if len(t):
            v, back = np.unique(np.round(t.reshape(-1, 3), 6), axis=0, return_inverse=True)
            out.append((name, np.stack([v[:, 0], -v[:, 2], -v[:, 1]], -1), back.reshape(-1, 3)))
    return out, {k: r[k] for k in ('fit_iou', 'fit_hole_fill', 'n_controls')}


# --- motion ------------------------------------------------------------------------------

def sheet_chains(shape, n=13):
    """The 26 guide chains, down the outer sheet."""
    y = np.linspace(40, 500, n)
    start = np.interp(y, [0, 120, 180, 260, 350, 440], [104, 98, 72, 50, 30, 22])
    return [shape.at(np.radians(start + u * (360 - 2 * start)), y).tolist() for u in np.linspace(0, 1, 26)]


def lock_chains(shape, chosen=None, n=13):
    """One chain per lock, down its middle."""
    ls = traced()
    out = []
    for l in ls if chosen is None else [ls[i] for i in chosen]:
        m = rails(shape, l)[0].mean(1)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(m, axis=0), axis=1))]
        out.append(np.stack([np.interp(np.linspace(0, s[-1], n), s, m[:, k]) for k in range(3)], 1).tolist())
    return out


def swing(pieces, chains, own):
    r = node({'swing': {'chains': chains, 'pieces': [{'v': np.round(v, 3).tolist(), **({'chain': i} if own else {})} for i, (_, v, _) in enumerate(pieces)]}})['swing']
    cuts = np.cumsum([0] + [len(v) for _, v, _ in pieces])
    poses = [np.array(p).reshape(-1, 3) for p in r['poses']]
    return [[(n, p[a:b], t) for (n, _, t), a, b in zip(pieces, cuts, cuts[1:])] for p in poses], r['simulate'], r['move']
