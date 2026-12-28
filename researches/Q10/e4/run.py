"""Painting a computed head from four level pictures: how to avoid doubled eyes and dirt under the chin.

Known heads: two textured VRM samples, drawn from four sides with side pictures that are 5 degrees off, painted back with
every arm and compared with the true head from new angles and from below. Own characters: painted from four video frames and
compared with other frames of the same video, which were not used for paint.

    python run.py --output result.json    (about five minutes on four cores)
"""
import argparse
import importlib.util
import io
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
spec = importlib.util.spec_from_file_location('q7_e4', ROOT / 'researches/Q7/e4/run.py')
shape = sys.modules.setdefault('q7_e4', importlib.util.module_from_spec(spec))
if not hasattr(shape, 'HeadSurface'):
    spec.loader.exec_module(shape)
from outline_surface import axes  # noqa: E402
from paint_views import drawn_marks, eye_marks, paint, project  # noqa: E402
from topology_gate import GLB  # noqa: E402

known, drawn = shape.known, shape.drawn
H, SIZE, ORIGIN = 500, (700, 900), (450, 60)  # picture size (rows, columns) and place of x = z = 0, y = 0
ARMS = {'switch at 52° (Q7/e3)': {'join': 52, 'one_eye': False, 'flat_shade': False}, 'switch at 65°': {'join': 65, 'one_eye': False, 'flat_shade': False},
        'side picture shifted to fit': {'join': 52, 'one_eye': False, 'flat_shade': False}, 'one picture per eye': {'flat_shade': False}, 'one picture per eye + flat jaw shade': {}}
VIEWS = [(0, 0), (45, 0), (315, 0), (0, -35), (45, -35)]  # yaw and pitch of the pictures shown; negative looks from below
# all textured parts of the two samples; e2 only needs their shape
PARTS = {'Seed-san': [('head', 0), ('head', 1), ('head', 2)], 'pixiv sample': [('Face', k) for k in range(7)] + [('Body', 0), ('Body', 4)]}


# --- pictures of a cloud of coloured points -----------------------------------------------

def nearest(points, yaw, pitch=0, size=SIZE, origin=ORIGIN):
    """Number of the nearest point in every pixel, and where there is one."""
    right, down, view = (a.astype(np.float32) for a in axes(yaw, pitch))
    p = points.astype(np.float32)
    u, v, depth = np.round(p @ right + origin[0]).astype(int), np.round(p @ down + origin[1]).astype(int), p @ view
    ok = np.flatnonzero((u >= 0) & (u < size[1]) & (v >= 0) & (v < size[0]))
    pixel, best = v[ok] * size[1] + u[ok], np.full(size[0] * size[1], -np.inf, np.float32)
    np.maximum.at(best, pixel, depth[ok])
    found, front = np.full(len(best), -1), depth[ok] == best[pixel]
    found[pixel[front]] = ok[front]
    found = found.reshape(size)
    near = ndi.distance_transform_edt(found < 0, return_distances=False, return_indices=True)
    return found[near[0], near[1]], ndi.binary_closing(found >= 0, iterations=2) | (found >= 0)


def dense(grid, times=5):
    """Finer grid of the same rings; the last axis holds the values."""
    levels, around = grid.shape[:2]
    a, b = np.meshgrid(np.linspace(0, levels - 1, levels * times), np.arange(around * times) / times, indexing='ij')
    return np.stack([ndi.map_coordinates(np.concatenate([grid[..., k], grid[:, :1, k]], 1), [a, b], order=1).ravel() for k in range(grid.shape[2])], -1)


# --- a head on a grid ---------------------------------------------------------------------

class Grid:
    def __init__(self, s, r):
        self.P, self.n = s.mesh(r)
        self.height, self.x, self.y, self.z = s.height, self.P[..., 0], self.P[..., 1], self.P[..., 2]
        turn = np.abs(np.degrees(np.arctan2(self.n[..., 0], self.n[..., 2])))
        self.seen, self.points = {}, dense(self.P)
        self.where = dense(np.stack([turn, self.y / s.height, self.n[..., 1]], -1))

    def painted(self, pictures, low, **options):
        return paint(self.x, self.y, self.z, self.n, self.height, pictures, low, **options)

    def picture(self, colour, yaw, pitch=0, **place):
        """rgb, mask and the surface under each pixel: turn of the normal, height, downward part of the normal."""
        key = (yaw, pitch, *place.values())
        if key not in self.seen:
            self.seen[key] = nearest(self.points, yaw, pitch, **place)
        found, hit = self.seen[key]
        return dense(colour)[found], hit, self.where[found]


def shifted(grid, pictures, band):
    """Slide each side picture so that it agrees best with the front picture where they meet."""
    facing = np.degrees(np.arctan2(grid.n[..., 0], grid.n[..., 2]))
    front, out = project(*pictures[0], grid.x, grid.y, grid.z, 0), dict(pictures)
    for yaw, sign in ((90, 1), (270, -1)):
        meet = (facing * sign > 35) & (facing * sign < 58) & (grid.y > band[0] * grid.height) & (grid.y < band[1] * grid.height)
        rgb, mask, slide = pictures[yaw]
        cost = {d: np.abs(project(rgb, mask, slide + d, grid.x, grid.y, grid.z, yaw)[meet] - front[meet]).mean() for d in range(-24, 25, 2)}
        out[yaw] = (rgb, mask, slide + min(cost, key=cost.get))
    return out


def arms(grid, pictures, low, band):
    moved = shifted(grid, pictures, band)
    return {name: grid.painted(moved if 'shifted' in name else pictures, low, **o) for name, o in ARMS.items()}


def on_white(rgb, mask):
    return Image.fromarray(np.where(mask[..., None], rgb, 255).clip(0, 255).astype(np.uint8)).crop((130, 0, 770, 640))


def difference(a, b, use):
    """Mean colour difference in percent of the full range."""
    return float(np.abs(a - b)[use].mean() / 2.55)


# --- heads with a true texture ------------------------------------------------------------

def textured(name, more=(), lowest=H - 1):
    """The sample as a dense cloud: points as in `known.head`, flat colour with a drawn shadow below a line from chin to ear.
    `more` parts and a `lowest` row beyond the chin add the neck."""
    glb, parts = GLB(known.fetch(name)), known.HEADS[name]
    meshes = known.read_glb(known.fetch(name))
    base = np.vstack([meshes[f'{node}/{k}'][0] for node, k in parts['parts']])
    top, scale = base[:, 1].max(), H / (base[:, 1].max() - parts['neck'])
    nodes, points, colours = {n.get('name'): n for n in glb.doc['nodes'] if 'mesh' in n}, [], []
    for node, k in [*PARTS[name], *more]:
        p, tri = meshes[f'{node}/{k}']
        p = np.stack([p[:, 0], top - p[:, 1], p[:, 2]], 1) * scale
        primitive = glb.doc['meshes'][nodes[node]['mesh']]['primitives'][k]
        uv = np.array(glb.values(primitive['attributes']['TEXCOORD_0']))
        texture = glb.doc['textures'][glb.doc['materials'][primitive['material']]['pbrMetallicRoughness']['baseColorTexture']['index']]
        view = glb.doc['bufferViews'][glb.doc['images'][texture['source']]['bufferView']]
        start = view.get('byteOffset', 0)
        im = np.asarray(Image.open(io.BytesIO(bytes(glb.bin[start:start + view['byteLength']]))).convert('RGBA')).astype(float)
        tri = tri[(p[tri][:, :, 1] < lowest + 31).any(1)]
        n = np.ceil(np.linalg.norm(p[tri] - np.roll(p[tri], 1, 1), axis=2).max(1) / .6).astype(int).clip(1, 400)
        for m in np.unique(n):
            i, j = np.meshgrid(np.arange(m + 1), np.arange(m + 1), indexing='ij')
            w = np.stack([i, j, m - i - j], -1)[i + j <= m] / m
            some = tri[n == m]
            at = np.einsum('ab,tbc->tac', w, uv[some]).reshape(-1, 2) % 1
            c = im[(at[:, 1] * im.shape[0]).astype(int), (at[:, 0] * im.shape[1]).astype(int)]
            ok = c[:, 3] > 127
            points.append(np.einsum('ab,tbc->tac', w, p[some]).reshape(-1, 3)[ok])
            colours.append(c[ok, :3])
    points, colours = np.vstack(points), np.vstack(colours)
    keep = points[:, 1] < lowest
    points, colours = points[keep], colours[keep]
    front, middle = points[(points[:, 1] > .85 * H) & (points[:, 1] < .95 * H), 2].max(), points[:, 2].mean()
    low = shape.EARS[name][1] + .04
    line = .96 - (.96 - low) * np.clip((front - points[:, 2]) / (front - middle), 0, 1)
    dim = points[:, 1] > line * H
    return points, np.where(dim[:, None], colours * [.82, .72, .72], colours)


def known_head(name):
    v, tri, s, _ = shape.load(name)
    grid = Grid(s, shape.solve(name, s, shape.drawings(v, tri, shape.LEVEL, 0), shape.LEVEL, shape.SMOOTH['proper'], True))
    points, colours = textured(name)
    low = shape.EARS[name][1] + .02
    band = (.42, low - .02)
    out, boards = {}, {}

    def true(yaw, pitch=0):
        found, hit = nearest(points, yaw, pitch)
        return colours[found], hit
    views = [(t, 0) for t in (0, 30, 45, 60, 300, 315, 330)] + [(0, -35), (45, -35), (315, -35)]
    real = {view: true(*view) for view in views}
    for off in (-5, 5):
        pictures = {yaw: (*true(yaw + (off if yaw in (90, 270) else 0)), -ORIGIN[0]) for yaw in (0, 90, 180, 270)}
        pictures = {yaw: (rgb[ORIGIN[1]:ORIGIN[1] + H], mask[ORIGIN[1]:ORIGIN[1] + H], slide) for yaw, (rgb, mask, slide) in pictures.items()}
        for arm, colour in arms(grid, pictures, low, band).items():
            for yaw, pitch in views:
                a, hit, on = grid.picture(colour, yaw, pitch)
                b, there = real[yaw, pitch]
                if pitch:
                    key, use = 'below the jaw', (on[..., 2] > .55) & (on[..., 1] > .8) & (on[..., 1] < .97)
                else:
                    key, use = 'front view' if yaw == 0 else 'eyes, 30 to 60°', (on[..., 1] > band[0]) & (on[..., 1] < band[1]) & (on[..., 0] < 75)
                out.setdefault(arm, {}).setdefault(key, []).append(difference(a, b, use & hit & there))
                if off == 5 and (yaw, pitch) in VIEWS:
                    boards[arm, (yaw, pitch)], boards['true head', (yaw, pitch)] = on_white(a, hit), on_white(b, there)
    return name, {a: {k: round(float(np.mean(v)), 2) for k, v in d.items()} for a, d in out.items()}, boards


# --- our own characters -------------------------------------------------------------------

def surface(name):
    """The smooth head of Q7/e4 from the whole video, with the angle of every frame."""
    old, frames = drawn.from_video(name), drawn.sequence(name)[0]
    masks = [drawn.film(name)[i]['mask'] for i in frames]
    return shape.surface_from(name, drawn.Free(name, len(masks[0])).outline(old['q']), masks, old['yaw'])


def character(name):
    s, r, yaw = surface(name)
    grid, outline, film, video = Grid(s, r), shape.outline_of(s, r), drawn.film(name), drawn.VIDEOS[name]
    pictures = {}
    for t in (0, 90, 180, 270):
        d = film[video['colour'][t]]
        pictures[t] = (d['rgb'], d['mask'], drawn.error(outline, d['mask'], name, t)[1])
    low, band = drawn.EARS[name][1] + .02, (.42, drawn.EARS[name][1])
    painted = arms(grid, pictures, low, band)
    frames, _ = drawn.sequence(name)
    out, used = {}, set(video['colour'].values())
    for i, t in zip(frames, yaw):
        t = (t + 180) % 360 - 180
        if i != video['colour'][0] and (i in used or not 20 < abs(t) < 70):
            continue
        d = film[i]
        slide = drawn.error(outline, d['mask'], name, t)[1]
        place = {'size': (s.height, d['mask'].shape[1]), 'origin': (-slide, 0)}
        for arm, colour in painted.items():
            a, hit, on = grid.picture(colour, t, **place)
            use = (on[..., 1] > band[0]) & (on[..., 1] < band[1]) & (on[..., 0] < 75) & hit & ndi.binary_erosion(d['mask'], iterations=8)
            out.setdefault(arm, {}).setdefault('used front frame' if i == video['colour'][0] else 'other frames, 20 to 70°', []).append(difference(a, d['rgb'].astype(float), use))
    boards = {(arm, view): on_white(*grid.picture(colour, *view)[:2]) for arm, colour in painted.items() for view in VIEWS}
    faults, first = eye_faults(grid, pictures, low, painted), out[next(iter(ARMS))]
    return name, {'frames checked': len(first['other frames, 20 to 70°']),
                  'arms': {a: {**{k: round(float(np.mean(v)), 2) for k, v in d.items()}, **{k: round(v, 1) for k, v in faults[a].items()}} for a, d in out.items()}}, boards


def eye_faults(grid, pictures, low, painted):
    """Per arm, in percent of the area of the eyes, brows and mouth of the front picture: marks of it that are lost, and stray
    marks next to the eyes that it does not have."""
    facing = np.degrees(np.arctan2(grid.n[..., 0], grid.n[..., 2]))
    turn, h = np.abs(facing), grid.y / grid.height
    seen = {yaw: project(*pictures[yaw], grid.x, grid.y, grid.z, yaw) for yaw in (0, 90, 270)}
    keep, _ = eye_marks(seen[0], np.where((facing > 0)[..., None], seen[90], seen[270]), turn, h, low)
    skin = (turn < 50) & (h > .4)
    marks = drawn_marks(seen[0], skin) & keep & (turn < 60)
    beside = ~keep & (turn > 30) & (turn < 72) & (h > .45) & (h < low + .02)
    return {arm: {'lost': 100 * float((marks & (np.abs(c - seen[0]).sum(-1) > 70)).sum() / marks.sum()),
                  'stray': 100 * float((drawn_marks(c, skin) & beside).sum() / marks.sum())} for arm, c in painted.items()}


def task(job):
    return known_head(job) if job in PARTS else character(job)


def run():
    with Pool(4) as pool:
        done = pool.map(task, [*shape.CHARACTERS, *PARTS], chunksize=1)
    result = {'known heads': {n: d for n, d, _ in done if n in PARTS}, 'characters': {n: d for n, d, _ in done if n not in PARTS}}
    return {n: x for n, _, x in done}, result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run()[1], indent=1) + '\n')
