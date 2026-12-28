"""How should a head that was computed from pictures end at the chin and pass into the neck?

Same outlines and angles for three arms: the surface of Q7/e4 cut at the chin, the same surface with the pictures cut lower,
and a closed head joined to a neck tube (base/fit/head_neck.py). Known heads: two VRM samples with their neck. Own
characters: Pilot, Manju and Willow from every fifth film frame, checked on frames in between.

    python run.py --output result.json    (about two minutes on four cores; needs the two samples of Q7/e2, downloaded once)
"""
import argparse
import importlib.util
import json
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
spec = importlib.util.spec_from_file_location('q10_e4', ROOT / 'researches/Q10/e4/run.py')
colour = importlib.util.module_from_spec(spec)
sys.modules['q10_e4'] = colour
spec.loader.exec_module(colour)
from head_neck import JoinedHead, closed_surface, head_samples, read_neck, settle  # noqa: E402
from mesh_report import mesh_report, read_glb  # noqa: E402
from outline_surface import HeadSurface, feature_smoothing, fit, outline_samples  # noqa: E402
from paint_views import paint  # noqa: E402

shape = colour.shape
known, drawn = shape.known, shape.drawn
ARMS = ('cut at the chin', 'cut lower', 'head and neck')
H, SHAPE, ORIGIN = 500, (620, 1000), (500, 0)
YAWS = list(range(0, 360, 15))
# Read off the pictures, as parts of the height from crown to chin: last neck row below the chin, last neck row at the nape
# (then a collar or the shoulders start), and where the model is cut.
NECK = {'Pilot': (1.02, .985, 1.05), 'Manju': (1.06, 1.02, 1.08), 'Willow': (1.10, 1.10, 1.12), 'Seed-san': (1.03, 1.03, 1.05), 'pixiv sample': (1.09, 1.09, 1.09)}
# Parts of the samples: with the neck, which one of them hides under a tight collar; chin row in the scale of Q7/e2.
WHOLE = {'Seed-san': ([('head', 0), ('head', 1), ('wear', 0)], 504), 'pixiv sample': ([('Face', 2), ('Face', 3), ('Body', 0), ('Body', 4)], 447)}
JUNCTION = .86  # rows below this belong to chin, jaw underside and neck


# --- three ways to build it -----------------------------------------------------------

def solve(arm, masks, yaws, slides, centre_z, height, neck_rows, ears, nose, move='slide'):
    """Model as a function (levels, turns) -> grid and normals, and the angles found."""
    keys = {'care': shape.is_nose(type('S', (), {'height': height, 'centre': np.array([0, 0, centre_z])}), nose), 'move': move}
    front, back, end = (f * height for f in neck_rows)
    if arm == 'head and neck':
        neck, _ = read_neck(masks, yaws, slides, 1.012 * height, front, back, height)
        s = closed_surface(height, centre_z)
        samples = [head_samples(m, t, x, neck, 1.01 * height, height // 62) for m, t, x in zip(masks, yaws, slides)]
        start = s.ball(.40)
    else:
        tall = height if arm == 'cut at the chin' else int(end)
        s = HeadSurface(tall, centre_z)
        samples = [outline_samples(m[:tall], height // 62, (-x, 0)) for m, x in zip(masks, slides)]
        start = s.ball()
    scale = height / s.height
    up, turn = feature_smoothing(s, tuple(np.array(nose) * scale), (.01, .02))
    r, yaws, _, _ = fit(s, start, [(t, 0) for t in yaws], samples, smooth_up=up, smooth_round=turn, skip=shape.is_ear(s, tuple(np.array(ears) * scale), 50, 135), **keys)
    if arm != 'head and neck':
        return Plain(s, r, height), yaws
    return settle(JoinedHead(s, r, neck, end), masks, yaws, slides, front, back), yaws


class Plain:
    """The surface of Q7/e4 with the interface of JoinedHead."""
    def __init__(self, s, r, height):
        self.s, self.r, self.height, self.foot, self.neck_row = s, r, height, s.height, None

    def mesh(self, levels=240, turns=360):
        return self.s.mesh(self.r, levels, turns)


PAINTED = 300, 480  # rows and columns of the painted grid


class Out:
    """What `write_textured_glb` of Q7/e4 expects."""
    def __init__(self, model):
        self.model, self.height, self.centre = model, model.height, model.s.centre

    def mesh(self, r, levels, around):
        return self.model.mesh(levels, around)


class OutJoined(Out):
    def texture_place(self, row, turn, levels):
        return self.model.texture_place(row, turn, levels, PAINTED)


def export(model, path=None, picture=None):
    """Write the GLB (72 rows by 72 columns), read it back: points in our coordinates, triangles, report."""
    with tempfile.TemporaryDirectory() as d:
        path = path or Path(d) / 'head.glb'
        shape.write_textured_glb(path, (OutJoined if isinstance(model, JoinedHead) else Out)(model), None, picture, 72, 72)
        v, tri = read_glb(path)['head/0']
    v = v * [1, -1, 1] * model.height + [0, 0, model.s.centre[2]]
    return v, tri, {**mesh_report(v, tri), 'folds': folds(v, tri, JUNCTION * model.height)}


def folds(v, tri, below):
    """Share of the edges in the chin and neck area, without the flat cut, that bend by more than 60 degrees."""
    _, weld = np.unique(np.round(v, 3), axis=0, return_inverse=True)
    t = weld.ravel()[tri]
    n = np.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]])
    size = np.linalg.norm(n, axis=1)
    n /= size[:, None] + 1e-12
    mid = v[tri].mean(1)
    use = (size > 1e-6) & (mid[:, 1] > below) & (v[tri][:, :, 1].min(1) < v[:, 1].max() - 1)
    edges = {}
    for k in np.flatnonzero(use):
        for a, b in ((0, 1), (1, 2), (2, 0)):
            edges.setdefault(tuple(sorted((t[k, a], t[k, b]))), []).append(k)
    pairs = np.array([e for e in edges.values() if len(e) == 2])
    return round(100 * float(((n[pairs[:, 0]] * n[pairs[:, 1]]).sum(1) < .5).mean()), 2)


# --- known heads -------------------------------------------------------------------------

def whole(name):
    """The sample with its neck: triangles, scaled so that the chin is at row H."""
    parts, chin = WHOLE[name]
    meshes, spot = read_glb(known.fetch(name)), known.HEADS[name]
    base = np.vstack([meshes[f'{node}/{k}'][0] for node, k in spot['parts']])
    top = base[:, 1].max()
    scale, points, tri, n = 500 / (top - spot['neck']) * H / chin, [], [], 0
    for node, k in parts:
        p, t = meshes[f'{node}/{k}']
        p = np.stack([p[:, 0], top - p[:, 1], p[:, 2]], 1) * scale
        t = t[(p[t][:, :, 1] < 620).all(1)]
        points.append(p), tri.append(t + n)
        n += len(p)
    ratio = 500 / chin
    return np.vstack(points), np.vstack(tri), tuple(np.array(spot['ears']) * ratio), tuple(np.array(spot['nose']) * ratio)


def outer_points(v, tri, lowest):
    """Points of the sample that can be seen from outside, evenly spread."""
    a, b, c = v[tri[:, 0]], v[tri[:, 1]], v[tri[:, 2]]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    rng = np.random.default_rng(0)
    k = rng.choice(len(tri), 400000, p=area / area.sum())
    s, t = np.sqrt(rng.random(len(k))), rng.random(len(k))
    p = a[k] * (1 - s)[:, None] + b[k] * (s * (1 - t))[:, None] + c[k] * (s * t)[:, None]
    seen = np.zeros(len(p), bool)
    for pitch in (0, -40, 40):
        for yaw in range(0, 360, 30):
            found, hit = colour.nearest(p * .3, yaw, pitch, (270, 330), (165, 60))  # coarse, so that nothing shows through between points
            seen[np.unique(found[hit])] = True
    p = p[seen & (p[:, 1] < lowest)]
    return p[rng.permutation(len(p))[:60000]]


def drawing(mask, rng):
    """Errors like those of an AI drawing: slow wobble of about .35% of the height and a slide of .3%."""
    wobble = [ndi.gaussian_filter(rng.normal(size=mask.shape), 25) for _ in range(2)]
    y, x = np.mgrid[:mask.shape[0], :mask.shape[1]]
    dy, dx = (w / w.std() * .35 * H / 100 for w in wobble)
    return ndi.map_coordinates(mask.astype(float), [y + dy, x + dx + rng.normal(0, .3 * H / 100)], order=1) > .5


def known_head(job):
    name, seed = job
    v, tri, ears, nose = whole(name)
    rng = np.random.default_rng(seed)
    real = [t + (rng.normal(0, 2) if seed else 0) for t in YAWS]
    masks = [known.silhouette(v, tri, SHAPE, t, 0, ORIGIN) for t in real]
    masks = [drawing(m, rng) for m in masks] if seed else masks
    p = v[v[:, 1] < .9 * H]
    centre_z, end = (p[:, 2].min() + p[:, 2].max()) / 2, NECK[name][1] * H
    truth = outer_points(v, tri, end - 3)
    turn = np.degrees(np.arctan2(np.abs(truth[:, 0]), truth[:, 2] - centre_z))
    ear = (truth[:, 1] > (ears[0] - .02) * H) & (truth[:, 1] < (ears[1] + .02) * H) & (turn > 45) & (turn < 140)
    out = {}
    for arm in ARMS:
        model, _ = solve(arm, masks, YAWS, [-ORIGIN[0]] * len(YAWS), centre_z, H, NECK[name], ears, nose)
        points, faces, report = export(model)
        cloud = colour.dense(model.mesh(300, 480)[0], 2)
        d = cKDTree(cloud).query(truth)[0] * 100 / H
        low = truth[:, 1] > JUNCTION * H
        chin = low & (truth[:, 1] < H - 2)  # the first arm ends at the chin, so it is judged down to there
        out[arm] = {'chin, jaw and neck, down to the chin': float(d[chin & ~ear].mean()), 'the same, down to the cut': float(d[low & ~ear].mean()),
                    'worst 5% there': float(np.percentile(d[chin & ~ear], 95)), 'rest of the head': float(d[~low & ~ear].mean()),
                    'bends over 60°, % of edges': report['folds'], 'crossings': report['selfCrossings']}
        if seed == 0:
            out[arm]['file'] = (points, faces)
    return name, seed, out


# --- own characters --------------------------------------------------------------------------

def pictures(name, frames):
    """Film frames from the crown down to below the neck rows."""
    v, out = drawn.VIDEOS[name], {}
    clip, rows = cv2.VideoCapture(str(ROOT / v['file'])), int(max(NECK[name][2], 1.06) * v['cut'])
    a, b, c, d = v['box']
    for i in range(max(frames) + 1):
        ok, im = clip.read()
        if i in frames:
            out[i] = drawn.figure(im[b:d + 80, a:c, ::-1], rows, v['ink'])
    return out


TILTED = {'Manju': (6.3, (304, 350))}  # her head leans in the front frames and not in the others: degrees and the point between the eyes


def level(name, x, y, back=False):
    """Place of a point of the front frame after the head was turned upright; `back` the other way."""
    if name not in TILTED:
        return x, y
    turn, (u, v) = np.radians(TILTED[name][0]) * (-1 if back else 1), TILTED[name][1]
    return u + (x - u) * np.cos(turn) - (y - v) * np.sin(turn), v + (x - u) * np.sin(turn) + (y - v) * np.cos(turn)


def upright(name, frame):
    """The front frame with the head upright."""
    if name not in TILTED:
        return frame
    h, w = frame['mask'].shape
    x, y = np.meshgrid(np.arange(w), np.arange(h))
    u, v = (q.astype(np.float32) for q in level(name, x, y, back=True))
    return {'rgb': cv2.remap(np.ascontiguousarray(frame['rgb']), u, v, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE),
            'mask': cv2.remap(frame['mask'].astype(np.uint8), u, v, cv2.INTER_NEAREST) > 0}


def painted(name, model, film, slides):
    """Texture from the four paint frames."""
    film = {**film, 0: upright(name, film[0])}
    grid, normal = model.mesh(*PAINTED)
    x, y, z = np.moveaxis(grid, 2, 0)
    height, low = model.height, drawn.EARS[name][1] + .02
    if model.neck_row is None:
        c = paint(x, y, z, normal, height, {t: (d['rgb'][:height], d['mask'][:height], slides[t]) for t, d in film.items()}, low)
    else:
        front, back, _ = NECK[name]
        turn = np.arange(grid.shape[1]) / grid.shape[1] * 2 * np.pi
        lowest = (back + (front - back) * (1 + np.cos(turn)) / 2) * height - 9
        c = paint(x, y, z, normal, height, {t: (d['rgb'], d['mask'], slides[t]) for t, d in film.items()}, low, neck=(model.neck_row, lowest, height), detail=4)
    c = np.concatenate([c, c[:, :1]], 1)
    return Image.fromarray(c.clip(0, 255).astype(np.uint8)).resize((2048, 1024), Image.LANCZOS)


def character(name):
    s0, r0, yaws = colour.surface(name)
    outline, height = shape.outline_of(s0, r0), s0.height
    frames = drawn.sequence(name)[0]
    turn = np.degrees(np.unwrap(np.radians(yaws)))
    between = [i + 2 for i, a, b in zip(frames, turn, turn[1:]) if abs(b - a) < 25]  # not across the jump in Manju's film
    paint_at = drawn.VIDEOS[name]['colour']
    film = pictures(name, {*frames.tolist(), *between, *paint_at.values()})

    def slide(i, t):
        return drawn.error(outline, film[i]['mask'][:height], name, t)[1]
    masks, slides = [film[i]['mask'] for i in frames], [slide(i, t) for i, t in zip(frames, yaws)]
    out, files, spare = {}, {}, Path(tempfile.mkdtemp())
    (HERE / 'heads').mkdir(exist_ok=True)
    foot = int(NECK[name][1] * height) - 1
    for arm in ARMS:
        model, _ = solve(arm, masks, yaws, slides, s0.centre[2], height, NECK[name], (drawn.EARS[name][0] - .01, drawn.EARS[name][1] + .01), drawn.NOSE[name], 'turn')
        path = HERE / 'heads' / f'{name}.glb' if arm == ARMS[2] else spare / f'{arm}.glb'
        points, faces, report = export(model, path, painted(name, model, {t: film[i] for t, i in paint_at.items()}, {t: slide(i, t) for t, i in paint_at.items()}))
        low, under, rest = [], [], []
        for i in between:
            t, m = float(np.interp(i, frames, turn)), film[i]['mask']
            at = slide(i, t)
            mine = known.silhouette(points, faces, (len(m), 1600), t, 0, (800, 0))
            real = np.zeros_like(mine)
            real[:, 800 + int(round(at)):800 + int(round(at)) + m.shape[1]] = m
            wrong = (mine != real).sum(1) * 100 / height
            low.append(wrong[int(JUNCTION * height):min(foot, height - 1)].mean())
            if arm != ARMS[0] and foot > 1.03 * height:
                under.append(wrong[int(1.01 * height):foot].mean())
            rest.append(wrong[4:int((drawn.EARS[name][0] - .01) * height)].mean())
        out[arm] = {'chin and neck rows': round(float(np.mean(low)), 2), 'rows below the chin': round(float(np.mean(under)), 2) if under else None, 'rows above the ears': round(float(np.mean(rest)), 2),
                    'bends over 60°, % of edges': report['folds'], 'crossings': report['selfCrossings'], 'open edges': report['openEdges'], 'vertices': report['vertices'], 'triangles': report['triangles']}
        files[arm] = path
    return name, {'frames checked': len(between), 'arms': out}, files


def average(runs, name, arm, noisy):
    rows = [o[arm] for n, seed, o in runs if n == name and (seed > 0) == noisy]
    return {k: round(float(np.mean([r[k] for r in rows])), 2) for k in rows[0] if k != 'file'}


def task(job):
    return known_head(job) if isinstance(job, tuple) else character(job)


def run(seeds=4):
    with Pool(4) as pool:
        done = pool.map(task, [*drawn.VIDEOS, *((n, k) for k in range(seeds + 1) for n in WHOLE)], chunksize=1)
    runs, people = done[3:], done[:3]
    result = {'known heads': {n: {kind: {a: average(runs, n, a, kind == 'drawing errors') for a in ARMS} for kind in ('exact outlines', 'drawing errors')} for n in WHOLE},
              'characters': {n: r for n, r, _ in people}}
    return {'files': {n: f for n, _, f in people}, 'known': {n: o for n, k, o in runs if k == 0}}, result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run()[1], indent=1, ensure_ascii=False) + '\n')
