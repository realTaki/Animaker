"""Give any head GLB real ears from points marked in one side and one front picture.

    python base/fit/ears_from_pictures.py marks.json head.glb --check check.png            # look at the marks first
    python base/fit/ears_from_pictures.py marks.json head.glb --check check.png --output head-with-ears.glb

marks.json holds what an eye has to find, as [column, row] in the pictures (paths are relative to marks.json):

    {"side":  {"picture": "side.png", "crown": [c, r], "chin": [c, r], "nose": [c, r], "back": [c, r],
               "outer": [[c, r], ...], "hollow": [...], "bowl": [...]},
     "front": {"picture": "front.png", "crown": [c, r], "chin": [c, r], "cheek": [[c, r], ...],
               "ears": [[[c, r], ...], [[c, r], ...]]},
     "node": "head", "painted_ears": true, "style": {"root_width": 0.65}}

Where to put every point, how many, and what goes wrong: skills/design-to-3d/references/head-face/ears.md.
`ears` (outer edge of each ear, top to lobe) may be left out when the background is plain and no hair covers the ears; `cheek`,
`node`, `painted_ears` (is an ear drawn in the texture of the head?) and `style` (see ear_shell.Style) may be left out too.

The head needs to face +z with y up, without skin and morph targets. Other meshes of the file are kept. The front of the ear
takes the side picture, everything else the texture of the head. ear_shell.py makes the shape, Q2/e14 measures it.
"""
import argparse
import copy
import io
import json
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'qa')]
from ear_paint import ENLARGE, RIM, ear_offset  # noqa: E402
from ear_shell import Style, add_ears, ear_rings, inside_loop  # noqa: E402
from mesh_report import mesh_report, read_glb  # noqa: E402
from paint_views import spread  # noqa: E402
from topology_gate import GLB  # noqa: E402

H = 500.  # crown to chin in the head frame: x sideways, y down from the crown, z to the front
LOOPS = {'outer': (230, 40, 40), 'hollow': (30, 110, 230), 'bowl': (20, 150, 60)}


# --- the file --------------------------------------------------------------------------------

class Head:
    """One mesh of a GLB in the head frame, with its texture."""

    def __init__(self, path, node='head'):
        self.glb = GLB(path)
        doc = self.glb.doc
        places = [n for n in doc.get('nodes', []) if 'mesh' in n]
        found = [n for n in places if n.get('name') == node] or (places if len(places) == 1 else [])
        if len(found) != 1:
            raise SystemExit(f"which mesh is the head? Set \"node\" in the marks to one of {[n.get('name') for n in places]}")
        self.node_index = next(i for i, n in enumerate(doc['nodes']) if n is found[0])
        self.mesh = doc['meshes'][found[0]['mesh']]
        if len(self.mesh['primitives']) != 1 or 'skin' in found[0] or self.mesh['primitives'][0].get('targets'):
            raise SystemExit('the head must be one mesh with one material, without skin and morph targets: add the ears before rigging')
        part = self.mesh['primitives'][0]
        at = part['attributes']
        extra = set(at) - {'POSITION', 'NORMAL', 'TEXCOORD_0', 'TANGENT'}
        if extra:
            raise SystemExit(f'the new ears would have no values for {sorted(extra)}; remove these attributes first')
        local = np.array(self.glb.values(at['POSITION']), float)
        faces = np.array(self.glb.values(part['indices']), int).reshape(-1, 3) if 'indices' in part else np.arange(len(local)).reshape(-1, 3)
        world = read_glb(path)[f"{found[0].get('name', doc['nodes'].index(found[0]))}/0"][0]
        self.place = np.linalg.lstsq(np.c_[local, np.ones(len(local))], world, rcond=None)[0]  # node transforms
        self.points, weld = np.unique(world + 0., axis=0, return_inverse=True)
        self.tri = weld.reshape(-1)[faces]
        good = (self.tri != np.roll(self.tri, 1, 1)).all(1)
        self.tri, faces = self.tri[good], faces[good]
        self.normal = np.array(self.glb.values(at['NORMAL']), float)[faces] if 'NORMAL' in at else None
        self.material = copy.deepcopy(doc['materials'][part['material']]) if 'material' in part else {}
        colour = self.material.get('pbrMetallicRoughness', {}).get('baseColorTexture')
        if colour and 'TEXCOORD_0' in at:
            image = doc['images'][doc['textures'][colour['index']]['source']]
            view = doc['bufferViews'][image['bufferView']]
            start = view.get('byteOffset', 0)
            self.texture = np.asarray(Image.open(io.BytesIO(bytes(self.glb.bin[start:start + view['byteLength']]))).convert('RGB'))
            self.uv = np.array(self.glb.values(at['TEXCOORD_0']), float)[faces]
            over = max(-self.uv.min(), self.uv.max() - 1)
            if over > .25:
                raise SystemExit('the texture of the head repeats several times, so nothing can be added below it')
            if over > 1e-6:  # triangles that run on across the edge of a texture closed around the head
                size = np.array(self.texture.shape[1::-1])
                pad = np.ceil(over * size).astype(int) + 2
                self.texture = np.pad(self.texture, ((pad[1],) * 2, (pad[0],) * 2, (0, 0)), 'wrap')
                self.uv = (self.uv * size + pad) / (size + 2 * pad)
        else:
            self.texture, self.uv = None, np.full((*faces.shape, 2), .5)

    def set_frame(self, scale):
        """`scale`: head-frame units per unit of the file."""
        low, high = self.points.min(0), self.points.max(0)
        self.scale, self.origin = scale, np.array([(low[0] + high[0]) / 2, high[1], 0])
        self.v = (self.points - self.origin) * [1, -1, 1] * scale + 0.

    def back(self, v):
        """Points of the head frame in the units of the mesh before its node transforms."""
        world = v * [1, -1, 1] / self.scale + self.origin
        return (world - self.place[3]) @ np.linalg.inv(self.place[:3])


def raster(xy, values, shape, depth=None):
    """Draw triangles [t, 3, 2] with values [t, 3, k]; NaN where nothing is. The larger depth [t, 3] wins."""
    out, deep = np.full((*shape, values.shape[2]), np.nan), np.full(shape, -np.inf)
    a, b, c = xy[:, 0], xy[:, 1], xy[:, 2]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    low, high = np.floor(xy.min(1)).astype(int).clip(0), np.ceil(xy.max(1)).astype(int).clip(max=np.array(shape[::-1]) - 1)
    for i in np.flatnonzero((np.abs(area) > 1e-9) & (low <= high).all(1)):
        x, y = np.arange(low[i, 0], high[i, 0] + 1)[None] + .5 - a[i, 0], np.arange(low[i, 1], high[i, 1] + 1)[:, None] + .5 - a[i, 1]
        (p, q), (r, s) = b[i] - a[i], c[i] - a[i]
        m, n = (x * s - y * r) / area[i], (y * p - x * q) / area[i]
        w = np.stack(np.broadcast_arrays(1 - m - n, m, n), -1)
        box = np.s_[low[i, 1]:high[i, 1] + 1, low[i, 0]:high[i, 0] + 1]
        d = w @ depth[i] if depth is not None else np.zeros(w.shape[:2])
        hit = (w >= -1e-6).all(-1) & (d >= deep[box])
        deep[box][hit] = d[hit]
        out[box][hit] = w[hit] @ values[i]
    return out


# --- the pictures ----------------------------------------------------------------------------

class Side:
    """The side picture, turned so that the face points left."""

    def __init__(self, marks, folder):
        self.rgb = np.asarray(Image.open(folder / marks['picture']).convert('RGB'))
        self.mirrored = marks['nose'][0] > marks['back'][0]
        wide = self.rgb.shape[1]
        if self.mirrored:
            self.rgb = self.rgb[:, ::-1]
        self.px = {k: np.array(v, float) * ([-1, 1] if self.mirrored else 1) + ([wide - 1, 0] if self.mirrored else 0)
                   for k, v in marks.items() if k != 'picture'}
        self.crown, self.chin, self.nose, self.back = (self.px[k] for k in ('crown', 'chin', 'nose', 'back'))
        self.scale = H / (self.chin[1] - self.crown[1])  # head-frame units per pixel

    def set_front(self, z):
        """The tip of the nose lies at z."""
        self.z = z
        self.loops = [self.head(self.px[k]) for k in LOOPS]

    def head(self, p):
        """[column, row] -> (y, z)"""
        return np.stack([(p[..., 1] - self.crown[1]) * self.scale, self.z - (p[..., 0] - self.nose[0]) * self.scale], -1)

    def pixel(self, q):
        """(y, z) -> [column, row]"""
        return np.stack([self.nose[0] + (self.z - q[..., 1]) / self.scale, self.crown[1] + q[..., 0] / self.scale], -1)


class Front:
    """The front picture, set upright by the line from crown to chin."""

    def __init__(self, marks, folder):
        self.rgb = np.asarray(Image.open(folder / marks['picture']).convert('RGB'))
        self.crown, chin = np.array(marks['crown'], float), np.array(marks['chin'], float)
        self.down = (chin - self.crown) / np.linalg.norm(chin - self.crown)
        self.right = np.array([self.down[1], -self.down[0]])
        self.scale = H / np.linalg.norm(chin - self.crown)
        self.lean = float(np.degrees(np.arctan2(-self.down[0], self.down[1])))
        self.traced = [self.head(np.array(e, float)) for e in marks.get('ears', [])]
        self.cheek = self.head(np.array(marks['cheek'], float)) if 'cheek' in marks else None

    def head(self, p):
        """[column, row] -> (x, y)"""
        d = (p - self.crown) * self.scale
        return np.stack([d @ self.right, d @ self.down], -1)

    def pixel(self, q):
        return self.crown + (q[..., :1] * self.right + q[..., 1:] * self.down) / self.scale

    def read(self, top, bottom):
        """Outer edge of both ears at even heights: (y, left x, right x)."""
        y = np.linspace(top, bottom, 60)
        if self.traced:
            sides = {}
            for e in self.traced:
                e = e[np.argsort(e[:, 1])]
                sides[np.sign(e[:, 0].mean())] = np.interp(y, e[:, 1], e[:, 0])
            one = next(iter(sides.values()))
            return y, sides.get(-1., -np.abs(one)), sides.get(1., np.abs(one))
        return y, *self.outline(y)

    def outline(self, y):
        """Left and right edge of everything that is not plain background."""
        im = self.rgb.astype(float)
        frame = np.concatenate([im[:3].reshape(-1, 3), im[:, :3].reshape(-1, 3), im[:, -3:].reshape(-1, 3)])
        paper = np.median(frame, 0)
        if np.mean(np.abs(frame - paper).max(1) > 25) > .1:
            raise SystemExit('the background of the front picture is not plain: mark the outer edge of the ears as "ears" in "front"')
        x = np.arange(-.75 * H, .75 * H, .5)
        at = self.pixel(np.stack(np.meshgrid(x, y), -1))
        ink = np.stack([ndi.map_coordinates(im[..., k], [at[..., 1], at[..., 0]], order=1, mode='nearest') for k in range(3)], -1)
        figure = ndi.binary_opening(np.abs(ink - paper).max(-1) > 25, np.ones((1, 5)))
        if not figure.any(1).all() or figure[:, 0].any() or figure[:, -1].any():
            raise SystemExit('the head does not stand free in the front picture: mark the outer edge of the ears as "ears" in "front"')
        return x[figure.argmax(1)], x[len(x) - 1 - figure[:, ::-1].argmax(1)]


def edges(v, tri, axis, rows):
    """Smallest and largest coordinate of the mesh along `axis` at each height."""
    a, b = v[tri].reshape(-1, 3), v[np.roll(tri, -1, 1)].reshape(-1, 3)
    out = []
    for y in rows:
        on = (np.minimum(a[:, 1], b[:, 1]) <= y) & (np.maximum(a[:, 1], b[:, 1]) >= y) & (a[:, 1] != b[:, 1])
        t = (y - a[on, 1]) / (b[on, 1] - a[on, 1])
        x = a[on, axis] + t * (b[on, axis] - a[on, axis])
        out.append((x.min(), x.max()) if len(x) else (np.nan, np.nan))
    return np.array(out).T


# --- checks ----------------------------------------------------------------------------------

def crosses(loop):
    """True when a closed loop runs through itself."""
    a, b = loop, np.roll(loop, -1, 0)
    d, n = b - a, len(loop)

    def left(o, w, p):
        return w[0] * (p[1] - o[1]) - w[1] * (p[0] - o[0])
    return any(left(a[i], d[i], a[j]) * left(a[i], d[i], b[j]) < 0 and left(a[j], d[j], a[i]) * left(a[j], d[j], b[i]) < 0
               for i in range(n) for j in range(i + 2, n) if (j + 1) % n != i)


def checks(head, side, front, read, painted):
    """What can be said about the marks before anything is built: list of (ok, sentence)."""
    outer, hollow, bowl = side.loops
    out = []

    def say(ok, text):
        out.append((bool(ok), text))
    for name, loop, least in (('outer', outer, 12), ('hollow', hollow, 10), ('bowl', bowl, 8)):
        say(len(loop) >= least, f'{name}: {len(loop)} points (at least {least})')
        say(not crosses(loop), f'{name}: the points run around in order')
    for a, b, name in ((hollow, outer, 'hollow inside outer'), (bowl, hollow, 'bowl inside hollow')):
        part = inside_loop(a, b.mean(0) + (b - b.mean(0)) * 1.06).mean()
        say(part > .85, f'{name}: {100 * part:.0f}% of its points (more than 85%)')
    size = np.ptp(outer[:, 0])
    y, left, right = read
    try:
        rows = np.linspace(.12 * H, outer[:, 0].min() - .1 * size, 20)
        more = 100 * np.mean(np.subtract(*edges(head.v, head.tri, 0, rows)[::-1]) / np.subtract(*front.outline(rows)[::-1]) - 1)
        say(abs(more) < 3, f'above the ears the model is {more:+.1f}% wide against the front picture (within 3%; else check crown, chin, nose and back)')
    except SystemExit:
        pass  # hair or a busy background: compare by eye in the picture of --check
    say(abs(front.lean) < 10, f'front picture leans {front.lean:+.1f} degrees (corrected; within 10)')
    tilt = np.polyfit(y, left + right, 1)[0]
    say(abs(np.mean(left + right)) < .04 * H, f'front picture: middle of the ears is {100 * np.mean(left + right) / 2 / H:+.1f}% of the head height beside the line from crown to chin (within 2%)')
    say(abs(tilt) < .5, 'front picture: both ears have the same height')
    if front.traced:
        for e in front.traced:
            off = max(abs(e[:, 1].min() - outer[:, 0].min()), abs(e[:, 1].max() - outer[:, 0].max())) / size
            say(off < .15, f'ear in the front picture starts and ends within {100 * off:.0f}% of the ear height from the side picture (within 15%)')
    rows = np.linspace(outer[:, 0].min() + .15 * size, outer[:, 0].max() - .15 * size, 12)
    beside = edges(head.v, head.tri, 0, rows)[1]
    stands = np.interp(rows, y, (right - left) / 2) - beside
    say(stands.max() > .08 * size, f'the ear stands out up to {100 * stands.max() / size:.0f}% of its height beside the head (more than 8%)')
    if front.cheek is not None:
        c = np.c_[np.abs(front.cheek[:, 0]), front.cheek[:, 1]]
        c = c[np.argsort(c[:, 1])]
        at = np.linspace(c[0, 1], c[-1, 1], 20)
        extra = 100 * (edges(head.v, head.tri, 0, at)[1].mean() / np.interp(at, c[:, 1], c[:, 0]).mean() - 1)
        say(abs(extra) < 3, f'the head is {extra:+.1f}% wide against the cheek line (within 3%; else fit the head again with drawn_line first)')
    if painted is not None:
        say(max(map(abs, painted)) < .025 * H, f'the drawn ear in the texture lies {painted[0] / H * 100:+.1f}% down and {painted[1] / H * 100:+.1f}% forward from the traced one (within 2.5%)')
    return out


def overlay(path, head, side, front, read, made=None):
    """The marks over the pictures, whole and close, with the outline of the model before (grey) and after (orange)."""
    rows = np.linspace(2, H * .97, 150)
    outer = side.loops[0]
    size = np.ptp(outer[:, 0])
    panels = []

    def panel(rgb, box, draw):
        (x0, y0), (x1, y1) = np.min(box, 0), np.max(box, 0)
        k = 760 / (y1 - y0)
        im = Image.fromarray(rgb).transform((round((x1 - x0) * k), 760), Image.AFFINE, (1 / k, 0, x0, 0, 1 / k, y0), Image.BICUBIC, fillcolor=(255, 255, 255))
        d = ImageDraw.Draw(im)
        draw(d, lambda p: [tuple(q) for q in ((np.atleast_2d(p) + .5 - [x0, y0]) * k).tolist()])
        panels.append(im)

    def dots(d, points, colour, r=2):
        for x, y in points:
            if x == x:
                d.ellipse((x - r, y - r, x + r, y + r), fill=colour)
    outlines = [((130, 130, 130), head.v, head.tri), *([((255, 130, 0), *made)] if made else [])]

    def on_side(d, at):
        for colour, v, tri in outlines[:1]:
            for z in edges(v, tri, 2, rows):
                dots(d, at(side.pixel(np.c_[rows, z])), colour)
        for name, loop in zip(LOOPS, side.loops):
            p = at(side.pixel(loop))
            d.line([*p, p[0]], fill=LOOPS[name], width=2)
            dots(d, p, LOOPS[name], 3)
        dots(d, at(np.array([side.crown, side.chin, side.nose, side.back])), (200, 0, 200), 6)

    def on_front(d, at):
        for colour, v, tri in outlines:
            for x in edges(v, tri, 0, rows):
                dots(d, at(front.pixel(np.c_[x, rows])), colour)
        y, left, right = read
        for x in (left, right):
            d.line(at(front.pixel(np.c_[x, y])), fill=LOOPS['outer'], width=2)
        if front.cheek is not None:
            d.line(at(front.pixel(front.cheek)), fill=LOOPS['hollow'], width=2)
            dots(d, at(front.pixel(front.cheek)), LOOPS['hollow'], 3)
        d.line(at(np.array([front.crown, front.pixel(np.array([[0, H]]))[0]])), fill=(200, 0, 200), width=2)
    z = np.array([head.v[:, 2].min(), head.v[:, 2].max()])
    y = np.array([-.06 * H, 1.04 * H])
    panel(side.rgb, side.pixel(np.array([[y[0], z[1] + 30], [y[1], z[0] - 30]])), on_side)
    middle, half = outer.mean(0), .75 * size
    panel(side.rgb, side.pixel(np.array([middle + [-half, half], middle + [half, -half]])), on_side)
    wide = np.abs(read[1:]).max() + 30
    corners = front.pixel(np.array([[a * wide, b] for a in (-1, 1) for b in y]))
    panel(front.rgb, corners, on_front)
    x = np.sign(front.cheek[:, 0].mean() if front.cheek is not None else 1) * np.abs(read[1:]).mean()
    panel(front.rgb, front.pixel(np.array([[x - half, middle[0] - half], [x + half, middle[0] + half]])), on_front)
    sheet = Image.new('RGB', (sum(p.width for p in panels) + 10 * (len(panels) - 1), 760), 'white')
    at = 0
    for p in panels:
        sheet.paste(p, (at, 0))
        at += p.width + 10
    sheet.save(path)


# --- paint and file --------------------------------------------------------------------------

def drawn_ear(head, loop, sign):
    """(dy, dz) from the traced ear to the ear drawn in the texture on one side of the head."""
    p = head.v[head.tri]
    off = p[..., 2].min() - 5
    side = (p[..., 0] * sign).max(1) > 0
    shape = (round(H * 1.05), round(p[..., 2].max() - off + 5))
    uv = raster(np.stack([p[side][..., 2] - off, p[side][..., 1]], -1), head.uv[side], shape, p[side][..., 0] * sign)
    tall, wide = head.texture.shape[:2]
    empty = np.isnan(uv[..., 0])
    uv = np.nan_to_num(uv)
    seen = head.texture[(uv[..., 1] * tall).astype(int).clip(0, tall - 1), (uv[..., 0] * wide).astype(int).clip(0, wide - 1)].astype(float)
    seen[empty] = np.median(seen[~empty], 0)
    return np.array(ear_offset(loop, seen, H, off))


def without_drawn_ears(head, loop, offsets, margin=(1.13, 1.22)):
    """The texture without the drawn ears, filled from the skin around them. offsets: {side: [(dy, dz), ...]}."""
    tall, wide = head.texture.shape[:2]
    at = raster(head.uv * [wide, tall], head.v[head.tri], (tall, wide))
    used, middle = np.isfinite(at[..., 0]), (loop.min(0) + loop.max(0)) / 2
    gone = np.zeros((tall, wide), bool)
    for sign, moves in offsets.items():
        for move in moves:
            big = middle + (loop - middle) * margin + move
            near = used & (at[..., 0] * sign > .2 * np.nanmax(np.abs(at[..., 0])))
            near &= (np.nan_to_num(at[..., 1:]) >= big.min(0)).all(-1) & (np.nan_to_num(at[..., 1:]) <= big.max(0)).all(-1)
            gone[near] |= inside_loop(at[near][:, 1:], big)
    if not gone.any():
        return head.texture
    # `spread` reaches some 30 pixels, so it works on a small copy in which an ear is no larger than that
    k = max(1, int(np.sqrt(gone.sum() / 2) / 40))
    a, b = -(-tall // k) * k, -(-wide // k) * k
    full = np.pad(head.texture.astype(float), ((0, a - tall), (0, b - wide), (0, 0)), 'edge')
    ok = np.pad(used & ~ndi.binary_dilation(gone, iterations=2), ((0, a - tall), (0, b - wide)))

    def small(x):
        return x.reshape(a // k, k, b // k, k, -1).mean((1, 3))
    share = small(ok.astype(float))
    fill = spread(small(full * ok[..., None]) / np.maximum(share, 1e-9), share[..., 0] < .5)
    place = [(np.arange(n) + .5) / k - .5 for n in (tall, wide)]
    fill = np.stack([ndi.map_coordinates(fill[..., c], np.meshgrid(*place, indexing='ij'), order=1, mode='nearest') for c in range(3)], -1)
    soft = np.clip(ndi.gaussian_filter(ndi.binary_dilation(gone, iterations=4).astype(float), 2), 0, 1)[..., None]
    return (head.texture * (1 - soft) + fill * soft).clip(0, 255).astype(np.uint8)


def hosts(head, at, sign):
    """Outermost head triangle and its weights under each (y, z) on one side; -1 beside the head."""
    p = head.v[head.tri]
    index, weight = np.full(len(at), -1), np.zeros((len(at), 3))
    a, e, f = p[:, 0, 1:], p[:, 1, 1:] - p[:, 0, 1:], p[:, 2, 1:] - p[:, 0, 1:]
    area = e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]
    ok = np.flatnonzero((np.abs(area) > 1e-6) & ((p[..., 0] * sign).max(1) > 0))
    for i, q in enumerate(at):
        d = q - a[ok]
        m = (d[:, 0] * f[ok, 1] - d[:, 1] * f[ok, 0]) / area[ok]
        n = (e[ok, 0] * d[:, 1] - e[ok, 1] * d[:, 0]) / area[ok]
        w = np.stack([1 - m - n, m, n], 1)
        hit = np.flatnonzero((w >= -1e-7).all(1))
        if len(hit):
            k = hit[np.argmax((w[hit] * p[ok[hit], :, 0]).sum(1) * sign)]
            index[i], weight[i] = ok[k], w[k]
    return index, weight


def dressed(head, v, tri, part, side, texture):
    """Corner normals and texture places of the head with ears, and its texture with the ear picture added below."""
    p, loop = v[tri], side.loops[0]
    old = {q.tobytes(): i for i, q in enumerate(head.v)}
    was = np.array([old.get((q + 0.).tobytes(), -1) if k < 0 else -1 for q, k in zip(v, part)])
    ring = part[tri]
    kept = (ring < 0).all(1)
    normal, uv = np.zeros_like(p), np.zeros((len(tri), 3, 2))

    smooth = np.zeros_like(v)
    across = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    for c in range(3):
        np.add.at(smooth, tri[:, c], across)
    if (smooth * (v - v.mean(0))).sum() < 0:
        smooth = -smooth
    if head.normal is not None:
        mean = np.zeros_like(head.v)
        for c in range(3):
            np.add.at(mean, head.tri[:, c], head.normal[:, c] * [1, -1, 1])
        smooth[was >= 0] = mean[was[was >= 0]]
    normal = smooth[tri]
    find = {tuple(sorted(t)): i for i, t in enumerate(head.tri.tolist())}
    for i in np.flatnonzero(kept):
        ids = was[tri[i]].tolist()
        t = find[tuple(sorted(ids))]
        order = [head.tri[t].tolist().index(q) for q in ids]
        uv[i] = head.uv[t][order]
        if head.normal is not None:
            normal[i] = head.normal[t][order] * [1, -1, 1]

    # skin below and behind the ear takes the texture of the head at the same height and depth
    skin = np.flatnonzero(~kept)
    for sign in (1, -1):
        mine = skin[np.sign(p[skin].mean(1)[:, 0]) == sign]
        host, _ = hosts(head, p[mine].mean(1)[:, 1:], sign)
        mine, host = mine[host >= 0], host[host >= 0]
        q = head.v[head.tri[host]]
        a, e, f, d = q[:, 0, 1:], q[:, 1, 1:] - q[:, 0, 1:], q[:, 2, 1:] - q[:, 0, 1:], p[mine][:, :, 1:] - q[:, :1, 1:]
        area = (e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0])[:, None]
        m, n = (d[..., 0] * f[:, None, 1] - d[..., 1] * f[:, None, 0]) / area, (e[:, None, 0] * d[..., 1] - e[:, None, 1] * d[..., 0]) / area
        carried = np.einsum('tcw,twk->tck', np.stack([1 - m - n, m, n], -1), head.uv[host])
        own, weight = hosts(head, p[mine][:, :, 1:].reshape(-1, 2), sign)
        exact = np.where(own[:, None] >= 0, (weight[..., None] * head.uv[own]).sum(1), np.nan).reshape(carried.shape)
        near = (np.abs(exact - carried) < .03).all((1, 2))  # else the triangle lies across a cut in the texture
        uv[mine] = np.where(near[:, None, None], exact, carried).clip(0, 1)

    where = side.pixel(loop)
    low, high = np.floor(where.min(0)).astype(int) - 6, np.ceil(where.max(0)).astype(int) + 7
    if low.min() < 0 or high[1] > side.rgb.shape[0] or high[0] > side.rgb.shape[1]:
        raise SystemExit('the traced ear touches the edge of its picture')
    patch = side.rgb[low[1]:high[1], low[0]:high[0]]
    spots = np.stack(np.mgrid[low[1]:high[1], low[0]:high[0]], -1).reshape(-1, 2)
    paper = ~inside_loop(spots, where[:, ::-1]).reshape(patch.shape[:2])
    near = ndi.distance_transform_edt(paper, return_distances=False, return_indices=True)
    patch = Image.fromarray(patch[near[0], near[1]])  # or the paper shows along the rim
    if texture is None:
        inside = side.rgb[tuple(spots[~paper.reshape(-1)].T)]
        texture = np.full((64, 256, 3), np.median(inside, 0), np.uint8)
    tall, wide = texture.shape[:2]
    grow = max(1, min(ENLARGE, (wide - 8) // patch.width, 1200 // patch.height))
    patch = patch.resize((patch.width * grow, patch.height * grow), Image.LANCZOS)
    sheet = Image.new('RGB', (wide, tall + 8 + patch.height), tuple(int(c) for c in texture.reshape(-1, 3).mean(0)))
    sheet.paste(Image.fromarray(texture), (0, 0))
    sheet.paste(patch, (0, tall + 8))
    front = ((ring >= 0) & (ring % 100 >= RIM)).all(1)
    uv = uv * [1, tall / sheet.height]
    uv[front] = ((side.pixel(p[front][..., 1:]) - low + .5) * grow + [0, tall + 8]) / sheet.size
    return normal, uv, sheet


def save(path, head, v, tri, normal, uv, sheet):
    """The file with its head replaced. Everything else that is still used is copied."""
    doc, glb = copy.deepcopy(head.glb.doc), head.glb
    turn = np.linalg.inv(head.place[:3])  # rows: world -> mesh
    normal = (normal * [1, -1, 1]) @ np.linalg.inv(turn).T
    normal = normal / np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-12)
    corner = np.concatenate([head.back(v[tri]), normal, uv], -1).reshape(-1, 8).astype('<f4')
    rows, index = np.unique(corner, axis=0, return_inverse=True)
    picture = io.BytesIO()
    sheet.save(picture, 'JPEG', quality=92)
    blocks = []

    def view(data, stride=None):
        blocks.append(data + b'\0' * (-len(data) % 4))
        return {'buffer': 0, 'byteOffset': sum(map(len, blocks[:-1])), 'byteLength': len(data), **({'byteStride': stride} if stride else {})}
    node = doc['nodes'][head.node_index]
    mesh_index = node['mesh']
    mesh = doc['meshes'][mesh_index]
    # glTF nodes may instance the same mesh. Give the selected node its own copy
    # before replacing the primitive so the other nodes keep their source mesh.
    if any(i != head.node_index and n.get('mesh') == mesh_index for i, n in enumerate(doc['nodes'])):
        mesh = copy.deepcopy(mesh)
        node['mesh'] = len(doc['meshes'])
        doc['meshes'].append(mesh)
    part = mesh['primitives'][0]
    for key in ('indices', 'attributes', 'material'):
        part.pop(key, None)
    # copy the views that something still uses
    accessors = {i for m in doc['meshes'] for q in m['primitives'] for i in (*q.get('attributes', {}).values(), *([q['indices']] if 'indices' in q else []), *(j for t in q.get('targets', []) for j in t.values()))}
    accessors |= {s['inverseBindMatrices'] for s in doc.get('skins', []) if 'inverseBindMatrices' in s} | {i for a in doc.get('animations', []) for s in a['samplers'] for i in (s['input'], s['output'])}
    materials = {q['material'] for m in doc['meshes'] for q in m['primitives'] if 'material' in q}

    def textures(x):
        if isinstance(x, dict):
            return {x['index']} if 'index' in x and set(x) <= {'index', 'texCoord', 'scale', 'strength', 'extensions'} else set().union(*map(textures, x.values()), set())
        return set().union(*map(textures, x), set()) if isinstance(x, list) else set()
    pictures = {doc['textures'][i]['source'] for m in [*(doc['materials'][i] for i in materials), {k: x for k, x in head.material.items() if k != 'pbrMetallicRoughness'}] for i in textures(m) if 'source' in doc['textures'][i]}
    views, new = [], {}

    def moved(i):
        if i not in new:
            b = glb.doc['bufferViews'][i]
            start = b.get('byteOffset', 0)
            new[i] = len(views)
            views.append({**{k: x for k, x in b.items() if k not in ('byteOffset', 'byteLength')}, **view(bytes(glb.bin[start:start + b['byteLength']]))})
        return new[i]
    for i, a in enumerate(doc['accessors']):
        for holder in (a, a.get('sparse', {}).get('indices', {}), a.get('sparse', {}).get('values', {})) if i in accessors else ():
            if 'bufferView' in holder:
                holder['bufferView'] = moved(holder['bufferView'])
    for i, im in enumerate(doc.get('images', [])):
        if i in pictures and 'bufferView' in im:
            im['bufferView'] = moved(im['bufferView'])

    def drop(name, keep, users):
        """Remove what nothing uses and renumber."""
        old = doc.get(name, [])
        number = {i: k for k, i in enumerate(sorted(keep))}
        doc[name] = [old[i] for i in sorted(keep)]
        for holder, key in users:
            holder[key] = number[holder[key]]
    drop('accessors', accessors, [*((q['attributes'], k) for m in doc['meshes'] for q in m['primitives'] for k in q.get('attributes', {})),
                                  *((q, 'indices') for m in doc['meshes'] for q in m['primitives'] if 'indices' in q),
                                  *((t, k) for m in doc['meshes'] for q in m['primitives'] for t in q.get('targets', []) for k in t),
                                  *((s, 'inverseBindMatrices') for s in doc.get('skins', []) if 'inverseBindMatrices' in s),
                                  *((s, k) for a in doc.get('animations', []) for s in a['samplers'] for k in ('input', 'output'))])
    blank = {'mimeType': 'image/png', 'uri': 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAAAAAA6fptVAAAACklEQVR4nGP4DwABAQEAG7buVgAAAABJRU5ErkJggg=='}
    doc['images'] = [im if i in pictures else dict(blank) for i, im in enumerate(doc.get('images', []))]  # keeps the numbers of textures

    arrays = [rows[:, :3], rows[:, 3:6], rows[:, 6:], index.reshape(-1).astype('<u4')]
    first = len(doc['accessors'])
    for a in arrays:
        views.append(view(a.tobytes()))
        flat = a.ndim == 1
        doc['accessors'].append({'bufferView': len(views) - 1, 'componentType': 5125 if flat else 5126, 'count': len(a), 'type': 'SCALAR' if flat else f'VEC{a.shape[1]}'})
    doc['accessors'][first].update(min=rows[:, :3].min(0).tolist(), max=rows[:, :3].max(0).tolist())
    views.append(view(picture.getvalue()))
    doc['images'].append({'bufferView': len(views) - 1, 'mimeType': 'image/jpeg'})
    doc.setdefault('samplers', []).append({'wrapS': 33071, 'wrapT': 33071, 'magFilter': 9729, 'minFilter': 9987})
    doc.setdefault('textures', []).append({'source': len(doc['images']) - 1, 'sampler': len(doc['samplers']) - 1})
    colour = head.material.setdefault('pbrMetallicRoughness', {'metallicFactor': 0, 'roughnessFactor': 1})
    if 'baseColorTexture' not in colour:
        colour.pop('baseColorFactor', None)
    colour['baseColorTexture'] = {'index': len(doc['textures']) - 1}
    doc.setdefault('materials', []).append(head.material)
    part.update(attributes={'POSITION': first, 'NORMAL': first + 1, 'TEXCOORD_0': first + 2}, indices=first + 3, material=len(doc['materials']) - 1)
    body = b''.join(blocks)
    doc.update(bufferViews=views, buffers=[{'byteLength': len(body)}])
    text = json.dumps(doc).encode()
    text += b' ' * (-len(text) % 4)
    chunks = struct.pack('<I4s', len(text), b'JSON') + text + struct.pack('<I4s', len(body), b'BIN\0') + body
    Path(path).write_bytes(struct.pack('<4sII', b'glTF', 2, 12 + len(chunks)) + chunks)


# --- all together ----------------------------------------------------------------------------

def make(marks_file, glb, check=None, output=None):
    """Returns (checks, report of the written head or None)."""
    marks, folder = json.loads(Path(marks_file).read_text()), Path(marks_file).parent
    head, side, front = Head(glb, marks.get('node', 'head')), Side(marks['side'], folder), Front(marks['front'], folder)
    # nose tip to back of the head gives the size of the model in the picture; the chin is hard to find on a mesh with a neck
    head.set_frame((side.back[0] - side.nose[0]) * side.scale / np.ptp(head.points[:, 2]))
    side.set_front(head.v[:, 2].max())
    outer = side.loops[0]
    read = front.read(outer[:, 0].min(), outer[:, 0].max())
    traced = -1 if side.mirrored else 1
    drawn = head.texture is not None and marks.get('painted_ears', True)
    places = {sign: drawn_ear(head, outer, sign) for sign in (1, -1)} if drawn else None
    found = checks(head, side, front, read, places[traced] if drawn else None)
    made = report = None
    if output:
        y, left, right = read
        style = Style(**marks.get('style', {}))
        try:
            v, tri, part = add_ears(head.v, head.tri, lambda a, b: ear_rings(a, b, *side.loops, lambda q: np.interp(q, y, (right - left) / 2), style))
        except ValueError as e:
            raise SystemExit(f'{e}. Look at the picture of --check: the loops must lie on the side of the head, away from other holes') from e
        texture = without_drawn_ears(head, outer, {s: [(0, 0), m] for s, m in places.items()}) if drawn else head.texture
        save(output, head, v, tri, *dressed(head, v, tri, part, side, texture))
        made = v, tri
        name = next(k for k in read_glb(output) if k.split('/')[0] == marks.get('node', 'head') or len(read_glb(output)) == 1)
        before, after = (mesh_report(*read_glb(f)[name]) for f in (glb, output))
        report = {k: (before[k], after[k]) for k in ('triangles', 'zeroArea', 'openEdges', 'overSharedEdges', 'wronglyTurnedEdges', 'folds', 'selfCrossings')}
    if check:
        overlay(check, head, side, front, read, made)
    return found, report


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('marks', type=Path)
    ap.add_argument('glb', type=Path)
    ap.add_argument('--check', type=Path, help='write a picture of the marks over the pictures')
    ap.add_argument('--output', type=Path, help='write the head with ears')
    args = ap.parse_args()
    found, report = make(args.marks, args.glb, args.check, args.output)
    for ok, text in found:
        print('ok   ' if ok else 'LOOK ', text)
    if report:
        for k, (a, b) in report.items():
            print('ok   ' if k == 'triangles' or b <= a else 'WRONG', f'{k}: {a} before, {b} after')
    sys.exit(any(not ok for ok, _ in found) or bool(report) and any(b > a for k, (a, b) in report.items() if k != 'triangles'))
