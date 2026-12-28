"""The drawings, the shared hair and the four fringes of Q3/e6. Units and axes are those of ../e8/scene.py."""
import json
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e8'))
from hair import clip, cowlick, grid, liner, rails, solid, traced  # noqa: E402
from scene import ROOT, SCALE, Shape, head, panels, unit, vertex_normals  # noqa: E402

READ = json.loads((HERE / 'drawings.json').read_text())
SPLIT = 62  # degrees from the front: hair beyond this is shared by all arms


def brow_line(name, label, size, cx, cy, k):
    """Where a build panel shows the brow, which is drawn over the hair and must not be taken for a strand."""
    m = np.zeros(size, np.uint8)
    p = np.array(READ[name]['front' if label == 0 else 'side']['brow'], float)
    for side in ((1, -1) if label == 0 else (1,)):
        cv2.polylines(m, [np.round(np.c_[p[:, 0] * side * k + cx, p[:, 1] * k + cy]).astype(np.int32)], False, 1, max(3, round(12 * k)))
    return m > 0


@lru_cache
def view(name, label):
    """A build panel (0 or 90): hair mask, ink, turning axis column, crown row and pixels per unit."""
    if name == 'Willow':
        d = panels()[label]
        at = (181, 147.5)[label // 90], (84, 85)[label // 90], SCALE
        hair = d['hair'].copy()
        if label == 0:  # colour alone loses the two slits and the edge under the brows, so the hand-read edge is used
            edge = np.array(READ[name]['front']['edge'], float)
            y, x = np.mgrid[:hair.shape[0], :hair.shape[1]]
            u, y = (x - at[0]) / at[2], (y - at[1]) / at[2]
            inside = (u >= edge[0, 0]) & (u <= edge[-1, 0]) & (y > 0) & (y < 200)
            slit = np.zeros(hair.shape, np.uint8)
            for gap in READ[name]['front']['gaps']:
                cv2.fillPoly(slit, [np.round(np.array(gap) * at[2] + at[:2]).astype(np.int32)], 1)
            hair = np.where(inside, (y <= np.interp(u, edge[:, 0], edge[:, 1])) & (slit == 0), hair)
        return hair, d['ink'] & ~brow_line(name, label, d['hair'].shape, *at), *at
    sheet = Image.open(ROOT / 'tasks/pilot/inputs/views/head-with-hair/head-eight-view.png').convert('RGB')
    x, y, cx, cy = {0: (30, 0, 218, 36), 90: (1320, 440, 223, 30)}[label]
    p = np.asarray(sheet.crop((x, y, x + 430, y + 391))).astype(float)
    light, warm = p.mean(2), p[..., 0] - p[..., 2]
    skin = warm > 12
    paper = (light > 185) & ~skin
    hair = ~skin & ~paper
    edge = np.array(READ[name]['front' if label == 0 else 'side']['edge'], float)
    u = np.arange(430) - cx
    low = np.interp(u, edge[:, 0], edge[:, 1]) + cy
    inside = (u >= edge[0, 0]) & (u <= edge[-1, 0])
    row = np.arange(391)[:, None]
    brow = np.array(READ[name]['front' if label == 0 else 'side']['brow'], float)
    for side in ((1, -1) if label == 0 else (1,)):  # the painted brow where it crosses bare skin
        by = np.interp(u * side, brow[:, 0], brow[:, 1], left=-99, right=-99) + cy
        gap = ndi.binary_closing(skin, np.ones((13, 1)))
        hair &= ~(gap & (np.abs(row - by) < 8))
    hair &= ~(inside & (row > low + 1))
    hair = ndi.binary_opening(hair)
    n = ndi.label(hair)[0]
    hair = n == np.argmax(np.bincount(n[n > 0]))
    ink = hair & (light < 48) & ~ndi.binary_opening(light < 52, np.ones((6, 6)))  # strand lines, not shade or highlight
    return hair, ink & ~brow_line(name, label, hair.shape, cx, cy, 1.), cx, cy, 1.


class Envelope(Shape):
    """The outer shape of the hair from the front and side panels alone."""

    def __init__(self, name, power=.88):
        self.power, rows = power, []
        top = []
        for label in (0, 90):
            h, _, cx, cy, k = view(name, label)
            top.append((np.flatnonzero(h.sum(1) > 8 * k)[0] - cy) / k)
        self.top = float(np.floor(min(top))) - 1
        self.y = np.arange(self.top + 4, 497, 6)
        for label in (0, 90):
            h, _, cx, cy, k = view(name, label)
            lo, hi = [], []
            for y in self.y:
                r = int(round(y * k + cy))
                x = np.flatnonzero(h[r]) if r < len(h) else []
                lo.append(np.nan if len(x) < 2 else (x[0] - cx) / k)
                hi.append(np.nan if len(x) < 2 else (x[-1] + 1 - cx) / k)
            rows += [lo, hi]
        face = (self.y > READ[name]['side']['chin_side']) & (self.y < 335)
        right, left, front, back = np.array(rows[0]), np.array(rows[1]), -np.array(rows[2]), -np.array(rows[3])
        front[face] = np.nan
        full = []
        for r in (left, right, front, back):
            ok = np.isfinite(r)
            full.append(np.interp(self.y, self.y[ok], r[ok]))
        self.square, axis = self.even(np.array(full))
        self.sign, self.axis = np.array([1, -1, 1, -1.]), axis[:, 0]


def facing(v, t):
    n = vertex_normals(v, t)
    return n * np.sign((n * (v - [0, 120, -30])).sum(1))[:, None]


def distance(name, p, n):
    """Signed distance, in units, to the drawn hair in the panel that each point faces. The right side mirrors the left."""
    front = np.abs(np.degrees(np.arctan2(n[:, 0], n[:, 2]))) < 45
    out = np.full(len(p), 9.)
    beyond = (p[:, 0] > READ[name]['front']['edge'][-1][0]) | (p[:, 0] < READ[name]['front']['edge'][0][0])
    for label in (0, 90):
        h, _, cx, cy, k = view(name, label)
        h = np.pad(h, ((0, 150), (0, 0)), mode='edge')
        d = ndi.gaussian_filter(ndi.distance_transform_edt(h) - ndi.distance_transform_edt(~h), 1.2) / k
        on = front if label == 0 else (~front | beyond) & (p[:, 1] < 285) & (np.abs(np.degrees(np.arctan2(n[:, 0], n[:, 2]))) < 135)
        u = p[on, 0] if label == 0 else -p[on, 2]
        out[on] = np.minimum(out[on], ndi.map_coordinates(d, [p[on, 1] * k + cy, u * k + cx], order=1, mode='nearest'))
    return np.where(p[:, 1] < 0, 9., out)


def painter(name):
    """The drawing's strand lines as paint, read from the panel that each resting point faces."""
    def paint(p, n):
        n = n * np.sign((n * (p - [0, 120, -30])).sum(1))[:, None]
        front, out = np.abs(np.degrees(np.arctan2(n[:, 0], n[:, 2]))) < 45, np.zeros(len(p), bool)
        for label in (0, 90):
            h, ink, cx, cy, k = view(name, label)
            on = front if label == 0 else ~front
            u = p[on, 0] if label == 0 else -p[on, 2]
            out[on] = ndi.map_coordinates((ink & ndi.binary_erosion(h, iterations=3)).astype(float), [p[on, 1] * k + cy, u * k + cx], order=1) > .45
        return out
    return paint


# --- shared by all arms ---------------------------------------------------------

def shell(name, shape, lo, hi, columns, lift=-3., bottom=215.):
    """Part of the puffy shell between two angles, cut along the drawing."""
    y = shape.top + (bottom - shape.top) * np.linspace(0, 1, 60) ** 1.5
    a = np.radians(np.linspace(lo, hi, columns))[None] * np.ones((len(y), 1))
    v, t = grid(shape, a, y, np.full(a.shape, lift))
    return clip(v, t, distance(name, v, facing(v, t)))


@lru_cache
def shared(name):
    """Scalp cover and all hair behind the temples: the sheet of Q3/e8 on this character's outer shape."""
    shape, low = Envelope(name), {'Willow': 215, 'Pilot': 330}[name]  # Pilot's side locks hang straight past the chin
    pieces = [('scalp', *liner(name=name)), ('left', *shell(name, shape, SPLIT, 122, 45, bottom=low)), ('right', *shell(name, shape, -122, -SPLIT, 45, bottom=low))]
    y = shape.top + (470 - shape.top) * np.linspace(0, 1, 56) ** 1.5
    start = np.interp(y, [0, 120, 180, 260, 350, 440], [104, 98, 72, 50, 50, 50])[:, None]
    a = np.radians(start + np.linspace(0, 1, 97)[None] * (360 - 2 * start))
    v, t = grid(shape, a, y, np.full(a.shape, -5.))
    pieces.append(('long', *clip(v, t, distance(name, v, facing(v, t)))))
    return shape, pieces + ([('cowlick', *cowlick())] if name == 'Willow' else [])


# --- the arms -------------------------------------------------------------------------

def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def painted(name):
    return [('shell', *shell(name, shared(name)[0], -SPLIT, SPLIT, 95))]


def slid(name, v, yaw):
    """The rejected build's rule: a view value in sixths of a step, then points slide up or down with it."""
    sixths = lambda q: np.round(np.clip(q, 0, 1) * 6) / 6
    c = np.cos(np.radians(yaw))
    V = max(sixths((.70 - c) / .55), .7 * sixths((.97 - c) / .24))
    shape = shared(name)[0]
    l, r, f, b = shape.curve(np.clip(v[:, 1], shape.top, 400))
    s = np.where(v[:, 0] > 0, v[:, 0] / np.maximum(l, 1), v[:, 0] / np.maximum(-r, 1))
    A = np.degrees(np.arcsin(np.clip(np.abs(s), 0, 1) ** (1 / shape.power)))
    k = (v[:, 1] - shape.top) / (215 - shape.top)
    out = v.copy()
    out[:, 1] += -25 * V * smooth(22, 38, A) * smooth(84, 66, A) * smooth(.36, .62, k) + 16 * (1 - V) * smooth(40, 49, A) * smooth(84, 68, A) * smooth(.45, .62, k)
    return out


def fringe_locks(name):
    """Tapered locks traced on the two build panels; the first five of Willow's seven, and her temples, are those of Q3/e8.
    A short cap closes the crown between their roots."""
    shape = shared(name)[0]
    ls = traced()[:7] if name == 'Willow' else READ['Pilot']['locks']
    made = []
    for l in ls:
        r, normal = rails(shape, l, name=name)
        if name == 'Pilot':  # resting on the skull leaves steps where a rail passes from its front to its side
            r[1:-1] = ndi.gaussian_filter1d(r, 2, axis=0, mode='nearest')[1:-1]
        made.append((r, normal, .036))
    return [('crown', *shell(name, shape, -SPLIT, SPLIT, 63, lift=-9., bottom=38.))] + [(l['name'], *m) for l, m in zip(ls, solid(made))]


def strip(name, gap=6.):
    """A sheet that leaves the outer shape at the crown and lies `gap` off the forehead, cut along the front drawing."""
    shape = shared(name)[0]
    q = head(name)[0].reshape(240, 360, 3)
    y = shape.top + (200 - shape.top) * np.linspace(0, 1, 60) ** 1.3
    a = np.radians(np.linspace(-SPLIT, SPLIT, 95))
    v, t = grid(shape, a[None] * np.ones((len(y), 1)), y, np.full((60, 95), -3.))
    v = v.reshape(60, 95, 3)
    for i, h in enumerate(y):
        ring = q[np.abs(q[:, 0, 1] - max(h, 0)).argmin()]
        x = np.sin(a) * (np.abs(ring[:, 0]).max() + gap)
        front = ring[ring[:, 2] > ring[:, 2].mean() - 20]
        front = front[np.argsort(front[:, 0])]
        z = np.interp(np.clip(x, front[0, 0], front[-1, 0]), front[:, 0], front[:, 2]) + gap / np.maximum(np.cos(a), .5)
        k = smooth(5, 70, h)
        v[i, :, [0, 2]] = (1 - k) * v[i, :, [0, 2]] + k * np.stack([x, z])
    v = v.reshape(-1, 3)
    h, _, cx, cy, k = view(name, 0)
    d = ndi.gaussian_filter(ndi.distance_transform_edt(h) - ndi.distance_transform_edt(~h), 1.2) / k
    f = np.where(v[:, 1] < 0, 9., ndi.map_coordinates(d, [v[:, 1] * k + cy, v[:, 0] * k + cx], order=1, mode='nearest'))
    edge = READ[name]['front']['edge']  # beyond the drawn fringe the temple locks take over
    side = np.where(v[:, 0] > 0, edge[-1][0] - v[:, 0], v[:, 0] - edge[0][0]) + 6 * (1 - smooth(20, 60, v[:, 1])) * 6
    return clip(v, t, np.minimum(f, side))


ARMS = ('painted shell', 'sliding edge', 'separate locks', 'strip and temple locks')


@lru_cache
def built(name):
    """Pieces of each arm, without the shared hair."""
    locks = fringe_locks(name)
    shell_ = painted(name)
    return {ARMS[0]: shell_, ARMS[1]: shell_, ARMS[2]: locks, ARMS[3]: [('strip', *strip(name))] + [l for l in locks if 'temple' in l[0]]}


def pieces(name, arm, yaw):
    """All hair of one arm as this camera angle shows it. Only the sliding edge depends on the angle."""
    own = built(name)[arm]
    if arm == ARMS[1]:
        own = [(n, slid(name, v, yaw), t) for n, v, t in own]
    return shared(name)[1] + own
