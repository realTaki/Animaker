"""Shared by Q3/e8 and Q3/e6: reference panels, fixed head, common hair shape, a z-buffer and the scores.

Units are pixels of the bald sheets as cut by Q7/e3: x is the wearer's left, y points down from the bald crown,
z is the front. Yaw 90 shows the face pointing left in the picture, so a picture shows u = x cos(yaw) - z sin(yaw).
"""
import importlib.util
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'base/qa'))

CHIN = 303.  # crown to chin of Willow's bald head; all percentages are of this
SCALE = .615  # panel pixels per unit: eye to chin and nose to mouth on the 0 degree panel
FITTED, CHECK, UNTOUCHED = (0, 90, 180, 270), (45, 315), (135, 225)
# label: picture column of the turning axis, picture row of the bald crown, yaw it is compared at
PLACE = {0: (181, 84, 0), 45: (152, 84, 20), 90: (147.5, 85, 90), 135: (138.7, 80, 133.5),
         180: (170, 76, 180), 225: (195.7, 66, 224.5), 270: (190.7, 71, 270), 315: (232, 69, 340)}


# --- the drawing -------------------------------------------------------------

def separate(rgb, paper):
    """Hair, body (skin and clothes) and ink of one drawn panel. Hair is the only yellow thing: green exceeds blue."""
    p = rgb.astype(float)
    light = p.mean(2)
    ink = (light < 190) & (ndi.uniform_filter(light, 9) - light > 6) | (light < 110)
    clear = ~ndi.binary_dilation(ink)
    weight = ndi.gaussian_filter(clear.astype(float), 2) + 1e-6
    soft = np.stack([ndi.gaussian_filter(p[..., c] * clear, 2) / weight for c in range(3)], -1)
    near = ndi.distance_transform_edt(weight < .05, return_distances=False, return_indices=True)
    soft = soft[near[0], near[1]]
    plain = np.abs(p - paper).max(2) < 9
    label, _ = ndi.label(plain)
    edge = np.unique(np.r_[label[0], label[-1], label[:, 0], label[:, -1]])
    figure = ndi.binary_opening(~np.isin(label, edge[edge > 0]))
    yellow = (p[..., 1] - p[..., 2]) / np.maximum(light, 40)  # relative, so that ink over hair still reads as hair
    hair = figure & (ndi.gaussian_filter(ndi.median_filter(yellow, 3), 1) > .085)
    rest, disc = figure & ~hair, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)).astype(bool)
    body = np.zeros_like(hair)
    label, n = ndi.label(ndi.binary_opening(rest, disc))
    for i in range(1, n + 1):  # skin and clothes are large and warmer than the paper seen through loops of hair
        at = label == i
        if at.sum() > 900 and (soft[at][:, 0] - soft[at][:, 2]).mean() > 21:
            body |= at
    body = ndi.binary_dilation(body, disc) & rest
    hair |= rest & ~body & (np.abs(p - paper).max(2) > 26)  # the drawn rim, thin tips and pale spots
    hair = ndi.binary_fill_holes(hair | body, None) & ~body & (hair | (ndi.uniform_filter(hair.astype(float), 5) > .75))
    lash = ndi.binary_dilation(ndi.binary_opening(light < 95, np.ones((4, 4))), iterations=2)
    label, n = ndi.label(lash)
    for i in range(1, n + 1):  # lashes are the only thick ink, and touch the eye's blue
        at = label == i
        if (p[..., 2] - p[..., 0] > 20)[ndi.binary_dilation(at, iterations=4)].sum() > 8:
            hair, body = hair & ~at, body | at
    label, n = ndi.label(~hair & ~body)
    small = ndi.sum(~hair & ~body, label, range(1, n + 1)) < 60
    hair |= np.isin(label, 1 + np.flatnonzero(small))
    label, n = ndi.label(hair)
    size = ndi.sum(hair, label, range(1, n + 1))
    for i in range(1, n + 1):  # neck shadow and ear hollows: small and enclosed by body
        at = label == i
        if size[i - 1] < size.max() * .05 and body[ndi.binary_dilation(at, iterations=2) & ~at].mean() > .5:
            hair, body = hair & ~at, body | at
    return hair, body, ink & figure


@lru_cache
def panels():
    """Willow's eight panels: masks in panel pixels, cowlick removed."""
    sheet = np.asarray(Image.open(ROOT / 'tasks/willow/inputs/views/head-with-hair/generated-eight-view.png').convert('RGB'))
    out = {}
    for k, label in enumerate(PLACE):
        x, y = (100, 505, 915, 1320)[k % 4], (2, 442)[k // 4]
        rgb = sheet[y:y + 394, x:x + 350]
        hair, body, ink = separate(rgb, np.array([253, 248, 245]))
        top = int(PLACE[label][1] - 20 * SCALE)
        hair[:top] = ndi.binary_opening(np.pad(hair, 20, mode='edge'), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)).astype(bool))[20:-20, 20:-20][:top]
        out[label] = {'rgb': rgb, 'hair': hair, 'body': body, 'ink': ink & hair}
    return out


def to_panel(label, u, y):
    cx, cy, _ = PLACE[label]
    return u * SCALE + cx, y * SCALE + cy


# --- the head ------------------------------------------------------------------

@lru_cache
def heads():
    """Q7/e3's own script, under another name than this folder's run.py."""
    spec = importlib.util.spec_from_file_location('q7e3', ROOT / 'researches/Q7/e3/run.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache
def head(name='Willow'):
    """Q7/e3's bald head as points, triangles and one colour per point."""
    q7 = heads()
    h = q7.Head(name, 'sheet', q7.from_sheet(name))
    n, m = h.x.shape
    v = np.stack([h.x, h.y, h.z], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(m), indexing='ij')
    a, b = i * m + j, i * m + (j + 1) % m
    return v, np.concatenate([np.stack([a, b, b + m], -1), np.stack([a, b + m, a + m], -1)]).reshape(-1, 3), h.colour.reshape(-1, 3)


# --- the common smooth outer shape -----------------------------------------------

class Shape:
    """One closed section per height through the four fitted outlines; `power` below 1 is boxier than an ellipse."""
    top = -50.

    def __init__(self, power=.88):
        self.power = power
        crown = [(np.flatnonzero((panels()[k]['hair'] | panels()[k]['body']).sum(1) > 8)[0] - PLACE[k][1]) / SCALE for k in FITTED]
        self.top = float(np.floor(min(crown))) - 1
        self.y = np.arange(self.top + 4, 497, 6)
        side = {}
        for label in FITTED:
            h = panels()[label]['hair'] | panels()[label]['body']
            hair = panels()[label]['hair']
            lo, hi = [], []
            for y in self.y:
                r = int(round(to_panel(label, 0, y)[1]))
                x = np.flatnonzero(hair[np.clip(r, 0, len(h) - 1)])
                lo.append(np.nan if len(x) < 2 else (x[0] - PLACE[label][0]) / SCALE)
                hi.append(np.nan if len(x) < 2 else (x[-1] + 1 - PLACE[label][0]) / SCALE)
            side[label] = np.array(lo), np.array(hi)
        face = (self.y > 135) & (self.y < 335)  # here the front outline is the face, not hair
        left = np.nanmean([side[0][1], -side[180][0]], 0)
        right = np.nanmean([side[0][0], -side[180][1]], 0)
        front = np.nanmean([np.where(face, np.nan, -side[90][0]), np.where(face, np.nan, side[270][1])], 0)
        back = np.nanmean([-side[90][1], side[270][0]], 0)
        rows = []
        for r in (left, right, front, back):
            ok = np.isfinite(r)
            r = np.interp(self.y, self.y[ok], r[ok])
            rows.append(r)
        self.square, axis = self.even(np.array(rows))
        self.sign, self.axis = np.array([1, -1, 1, -1.]), axis[:, 0]

    def even(self, rows):
        """Smoothed as squared reach from the axis under the crown, because a round top is straight in that measure."""
        axis = np.array([0, 0, -15, -15.])[:, None]
        r = (rows - axis) ** 2
        r = np.c_[2 * r[:, :1] - r[:, 6:0:-1], r, 2 * r[:, -1:] - r[:, -2:-8:-1]]  # its own continuation at both ends
        r = np.c_[np.zeros(4), np.maximum(ndi.gaussian_filter1d(r, 1.5, axis=1)[:, 6:-6], 1)]
        low = self.y.searchsorted(200) + 1
        r[2, low:] = ndi.gaussian_filter1d(r[2], 5, mode='nearest')[low:]
        return PchipInterpolator(np.r_[self.top, self.y], r, axis=1), axis

    def curve(self, y):
        shape = (4,) + (1,) * np.ndim(y)
        return self.sign.reshape(shape) * np.sqrt(np.maximum(self.square(y), 0)) + self.axis.reshape(shape)

    def at(self, a, y):
        """Point at azimuth-like angle a (radians, 0 front, positive to the wearer's left) and height y."""
        l, r, f, b = self.curve(np.clip(y, self.top, self.y[-1]))
        s, c = np.sin(a), np.cos(a)
        k = lambda v: np.sign(v) * np.abs(v) ** self.power
        return np.stack(np.broadcast_arrays((l + r) / 2 + (l - r) / 2 * k(s), y, (f + b) / 2 + (f - b) / 2 * k(c)), -1)

    def angle(self, label, u, y):
        """Angle of the point that a fitted panel shows at (u, y)."""
        l, r, f, b = self.curve(np.clip(y, self.top, self.y[-1]))
        inv = lambda v: np.sign(v) * np.abs(np.clip(v * .94, -.97, .97)) ** (1 / self.power)  # depth is unsure at the rim
        if label in (0, 180):
            x = u if label == 0 else -u
            a = np.arcsin(inv((x - (l + r) / 2) / ((l - r) / 2)))
            return a if label == 0 else np.pi - a
        z = -u if label == 90 else u
        a = np.arccos(inv((z - (f + b) / 2) / ((f - b) / 2)))
        return a if label == 90 else -a

    def normal(self, a, y):
        e = 1e-3
        da, dy = self.at(a + e, y) - self.at(a - e, y), self.at(a, y + 1.5) - self.at(a, y - 1.5)
        n = np.cross(da, dy)
        n = np.where((np.linalg.norm(n, axis=-1) < 1e-6)[..., None], [0., -1, 0], n)
        out = self.at(a, y) - np.array([0, 120., 0])
        n = n * np.sign((n * out).sum(-1))[..., None]
        return unit(n)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


# --- drawing -----------------------------------------------------------------------

def spread(first, count):
    group = np.repeat(np.arange(len(count)), count)
    return group, np.arange(len(group)) - np.repeat(np.cumsum(count) - count, count) + first[group]


def raster(xyz, tri, size, chunk=2_000_000):
    """Nearest triangle, corner weights and nearness at every pixel centre; -1 is empty."""
    h, w = size
    p = xyz[tri]
    area = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 1, 1] - p[:, 0, 1]) * (p[:, 2, 0] - p[:, 0, 0])
    lo = np.maximum(np.ceil(p[:, :, :2].min(1) - .5), 0).astype(int)
    hi = np.minimum(np.floor(p[:, :, :2].max(1) - .5), [w - 1, h - 1]).astype(int)
    ids = np.flatnonzero((np.abs(area) > 1e-9) & (hi >= lo).all(1))
    near, best, bary = np.full(h * w, -np.inf), np.full(h * w, -1), np.zeros((h * w, 3))
    which, y = spread(lo[ids, 1], hi[ids, 1] - lo[ids, 1] + 1)
    t = ids[which]
    wide = hi[t, 0] - lo[t, 0] + 1
    total, start = np.cumsum(wide), 0
    while start < len(t):
        stop = max(start + 1, int(np.searchsorted(total, (total[start - 1] if start else 0) + chunk)))
        g, x = spread(lo[t[start:stop], 0], wide[start:stop])
        tt, yy = t[start:stop][g], y[start:stop][g]
        a, b, c, s = p[tt, 0], p[tt, 1], p[tt, 2], area[tt]
        px, py = x + .5, yy + .5
        u = ((c[:, 0] - b[:, 0]) * (py - b[:, 1]) - (c[:, 1] - b[:, 1]) * (px - b[:, 0])) / s
        v = ((a[:, 0] - c[:, 0]) * (py - c[:, 1]) - (a[:, 1] - c[:, 1]) * (px - c[:, 0])) / s
        k = 1 - u - v
        z, at = u * a[:, 2] + v * b[:, 2] + k * c[:, 2], yy * w + x
        ahead = np.flatnonzero((u >= -1e-9) & (v >= -1e-9) & (k >= -1e-9) & (z > near[at]))
        order = ahead[np.lexsort((z[ahead], at[ahead]))]
        if len(order):
            pick = order[np.r_[np.flatnonzero(np.diff(at[order])), len(order) - 1]]
            near[at[pick]], best[at[pick]], bary[at[pick]] = z[pick], tt[pick], np.c_[u[pick], v[pick], k[pick]]
        start = stop
    return best.reshape(h, w), bary.reshape(h, w, 3), near.reshape(h, w)


def vertex_normals(v, t):
    p, out = v[t], np.zeros_like(v)
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    for k in range(3):
        np.add.at(out, t[:, k], n)
    return unit(out)


def project(v, yaw, scale, centre):
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    return np.stack([(v[:, 0] * c - v[:, 2] * s) * scale + centre[0], v[:, 1] * scale + centre[1], (v[:, 0] * s + v[:, 2] * c) * scale], -1)


def join(pieces):
    at = np.cumsum([0] + [len(p[0]) for p in pieces])
    return np.vstack([p[0] for p in pieces]), np.vstack([p[1] + a for p, a in zip(pieces, at)]), np.repeat(np.arange(len(pieces)), [len(p[1]) for p in pieces])


HAIR, SHADE, DEEP, INK, PAPER = (np.array(c, float) for c in ((252, 232, 200), (240, 208, 166), (222, 184, 142), (58, 42, 34), (253, 249, 246)))


def picture(pieces, yaw, size=(520, 460), scale=.8, centre=(230, 90), name='Willow', drawn=None, over=True, paint=None):
    """The one material of both studies. `pieces` are hair (points, triangles); piece 0 may be the liner.
    `drawn` maps a piece number to its resting points: those pieces carry the drawing's own strand lines as paint."""
    s = 2 if over else 1
    hv, ht, hc = head(name)
    v, t, part = join([(hv, ht), *pieces])
    q = project(v, yaw, scale * s, (centre[0] * s, centre[1] * s))
    hit, w, near = raster(q, t, (size[0] * s, size[1] * s))
    n = vertex_normals(v, t)
    f = np.maximum(hit, 0)
    pn = unit(np.einsum('hwk,hwkc->hwc', w, n[t[f]]))
    c, k = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    seen = np.stack([pn[..., 0] * c - pn[..., 2] * k, pn[..., 1], pn[..., 0] * k + pn[..., 2] * c], -1)
    seen *= np.sign(seen[..., 2:] + 1e-9)
    light = seen @ unit(np.array([-.45, -.62, .65]))
    who = np.where(hit >= 0, part[f], -1)
    out = np.broadcast_to(PAPER, (*hit.shape, 3)).copy()
    skin = np.vstack([hc, np.zeros((len(v) - len(hc), 3))])
    face = who == 0
    out[face] = np.einsum('hwk,hwkc->hwc', w, skin[t[f]])[face]
    hair = who > 0
    out[hair] = np.where((light > .12)[..., None], HAIR, np.where((light > -.25)[..., None], SHADE, DEEP))[hair]
    for number, rest in (drawn or {}).items():
        at = who == number + 1
        first = sum(len(p[0]) for p in pieces[:number]) + len(hv)
        corner = t[hit[at]] - first
        p = np.einsum('nk,nkc->nc', w[at], rest[corner])
        out[at] = np.where((paint or strands)(p, vertex_normals(rest, pieces[number][1])[corner[:, 0]])[:, None], INK, out[at])
    edge = np.zeros(hit.shape, bool)
    for ax in (0, 1):
        d = np.abs(np.diff(near, axis=ax, prepend=near.take([0], ax)))
        d[~np.isfinite(d)] = 1e9
        turn = (seen * np.roll(seen, 1, ax)).sum(-1)
        both = (who > 0) & (np.roll(who, 1, ax) > 0)
        jump = who != np.roll(who, 1, ax)
        edge |= jump & ((d > 1.5 * s) | ~both)
        edge |= both & ((d > 7 * scale * s) | (turn < .35))
    edge[0] = edge[:, 0] = False
    out[ndi.binary_dilation(edge, iterations=1) if over else edge] = INK
    im = Image.fromarray(out.clip(0, 255).astype(np.uint8))
    return np.asarray(im.resize((size[1], size[0]), Image.LANCZOS) if over else im), {'who': who, 'edge': edge, 'near': near, 'hair': hair, 'hit': hit}


def strands(p, n):
    """Is there a drawn strand line at these resting points? Each is read from the fitted panel it faces."""
    n = n * np.sign((n * (p - [0, 120, -30])).sum(1))[:, None]
    side = np.round(np.degrees(np.arctan2(n[:, 0], n[:, 2])) / 90).astype(int) % 4 * 90
    out = np.zeros(len(p), bool)
    for label in FITTED:
        on, t = side == label, np.radians(label)
        x, y = to_panel(label, p[on, 0] * np.cos(t) - p[on, 2] * np.sin(t), p[on, 1])
        ink = panels()[label]['ink'] & ndi.binary_erosion(panels()[label]['hair'], iterations=3)
        out[on] = ndi.map_coordinates(ink.astype(float), [y, x], order=1) > .45
    return out


# --- scores ------------------------------------------------------------------------

def border(mask, ignore):
    b = mask & ~ndi.binary_erosion(mask, border_value=1)
    return b & ~ignore


def outline_error(drawn, built, ignore, reach=5):
    """Mean two-way border distance in panel pixels, best over slides up to `reach`, and that slide."""
    a = border(drawn, ignore)
    to_a = ndi.distance_transform_edt(~a)
    ya, xa = np.nonzero(a)
    b = border(built & ~ignore, ndi.binary_dilation(ignore, iterations=3))
    yb, xb = np.nonzero(b)
    to_b = ndi.distance_transform_edt(~b)
    best = (np.inf, 0, 0)
    H, W = a.shape
    for dy in range(-reach, reach + 1):
        for dx in range(-reach, reach + 1):
            e = (to_a[np.clip(yb + dy, 0, H - 1), np.clip(xb + dx, 0, W - 1)].mean() + to_b[np.clip(ya - dy, 0, H - 1), np.clip(xa - dx, 0, W - 1)].mean()) / 2
            best = min(best, (e, dx, dy))
    return best


def tips(mask, ignore, arm=12 * SCALE, sharp=75):
    """Sharp outward corners of a mask's border: (row, column) of each."""
    out = []
    contours, _ = cv2.findContours(np.pad(mask, 2).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    for c in contours:
        p = c[:, 0].astype(float) - 2
        if len(p) < 6 * arm:
            continue
        p = np.stack([ndi.gaussian_filter1d(p[:, k], 1, mode='wrap') for k in (0, 1)], 1)
        n = int(round(arm))
        a, b = np.roll(p, n, 0) - p, np.roll(p, -n, 0) - p
        angle = np.degrees(np.arccos(np.clip((unit(a) * unit(b)).sum(1), -1, 1)))
        mid = p + (unit(a) + unit(b)) * 1.5
        r, q = np.clip(np.round(mid[:, 1]).astype(int), 0, mask.shape[0] - 1), np.clip(np.round(mid[:, 0]).astype(int), 0, mask.shape[1] - 1)
        angle = np.where(mask[r, q], angle, 180)
        low = (angle < sharp) & (angle == ndi.minimum_filter1d(angle, 2 * n + 1, mode='wrap'))
        out += [(p[i, 1], p[i, 0]) for i in np.flatnonzero(low)]
    return [t for t in out if not ignore[int(np.clip(t[0], 0, mask.shape[0] - 1)), int(np.clip(t[1], 0, mask.shape[1] - 1))]]
