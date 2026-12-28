"""Where do the horizontal bands on computed heads come from, and what removes them?

Known heads: the row method of e2 against one continuous surface (base/fit/outline_surface.py), with weak or proper smoothing,
with level views only or with six views from above and below added. Then the chosen setting on Pilot, Manju and Willow.
Every shown head is also written to a small textured GLB, and that file is read back and scored.

    python run.py --output result.json    (about five minutes on four cores; downloads the two sample heads of e2 once)
"""
import argparse
import importlib.util
import io
import json
import struct
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / 'base' / 'fit'), str(ROOT / 'base' / 'qa')]
sys.path.append(str(HERE.parent / 'e2'))


def study(name):
    """The runner of a neighbouring experiment; both are called run.py."""
    key = f'q7_{name}'
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, HERE.parent / name / 'run.py')
        sys.modules[key] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[key])
    return sys.modules[key]


known, drawn = study('e2'), study('e3')
from outline_surface import AROUND, LEVELS, HeadSurface, axes, feature_smoothing, fit, outer_points, outline_samples  # noqa: E402
from mesh_report import is_clean, mesh_report, read_glb  # noqa: E402
from section_rows import extents, mask_extents, rows_from_views, squareness  # noqa: E402

H, SHAPE, ORIGIN = 500, (1100, 1100), (550, 300)
LEVEL = [(yaw, 0) for yaw in range(0, 360, 15)]
TILTED = [(yaw, pitch) for pitch in (30, -30) for yaw in (0, 45, 90)]
EARS = {'Willow cage': None, 'Seed-san': (.50, .78), 'pixiv sample': (.43, .75)}  # the cage has no ears
NOSE = {n: tuple(np.array(known.HEADS[n]['nose'], float) / (390 if n == 'Willow cage' else 1)) for n in EARS}
SMOOTH = {'weak': .0005, 'proper': .01}
CHARACTERS = tuple(drawn.VIDEOS)


# --- heads with known shape ------------------------------------------------------

def cast(v, tri, s):
    """Farthest surface point in every direction, on the half grid of `s`; NaN where the head is open."""
    a, b, e = v[tri[:, 0]] - s.centre, v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]]
    n = np.cross(b, e)
    bb, ee, be, an = (b * b).sum(1), (e * e).sum(1), (b * e).sum(1), (a * n).sum(1)
    area = np.maximum(bb * ee - be * be, 1e-30)
    out = np.full(LEVELS * AROUND, np.nan)
    for i, d in enumerate(s.half.reshape(-1, 3)):
        slant = n @ d
        t = np.divide(an, slant, out=np.full(len(an), -1.), where=np.abs(slant) > 1e-12)
        p = t[:, None] * d - a
        pb, pe = (p * b).sum(1), (p * e).sum(1)
        x, y = (ee * pb - be * pe) / area, (bb * pe - be * pb) / area
        hit = (t > 0) & (x >= -1e-6) & (y >= -1e-6) & (x + y <= 1 + 1e-6)
        if hit.any():
            out[i] = t[hit].max()
    return np.minimum(out.reshape(LEVELS, AROUND), s.floor(s.half))


def filled(s, r):
    """Close the direction or two that rays miss at the crown or at the cut."""
    for j in range(AROUND):  # the cut and the crown can miss a direction or two
        ok = np.isfinite(r[:, j])
        r[:, j] = np.interp(np.arange(LEVELS), np.flatnonzero(ok), r[ok, j])
    return np.minimum(r, s.floor(s.half))


def load(name):
    v, tri = known.head(name, H)
    v = v.copy()
    v[:, 1] *= H / np.ptp(v[:, 1])
    s = HeadSurface(H, (v[:, 2].min() + v[:, 2].max()) / 2)
    return v, tri, s, cast(v, tri, s)


def disturb(samples, rng):
    """Errors like those of an AI drawing, in percent of height: slow wobble .35, pixel jitter .15, a slide of .3."""
    q, out = H / 100, []
    slide = rng.normal(0, .3 * q, 2)
    for k, o in enumerate(samples):
        o = dict(o)
        for edge in ('low', 'high'):
            n = len(o['at'])
            wobble = gaussian_filter1d(rng.normal(size=n + 40), 4)[20:-20] / .27
            o[edge] = o[edge] + .35 * q * wobble + rng.normal(0, .15 * q, n) + slide[k]
        out.append(o)
    return out


def masks_from(samples):
    """Row mask for the row method, so that both methods see the same disturbed outline."""
    o = samples[0]
    y, x = np.arange(H) + .5, np.arange(SHAPE[1]) + .5
    low, high = (np.interp(y, o['at'], o[k]) + ORIGIN[0] for k in ('low', 'high'))
    return (x >= low[:, None]) & (x < high[:, None])


def by_rows(name, s, samples):
    """The method of e2 and e3: every height read from front and side, one squareness from 45 degrees."""
    front, side, oblique = (masks_from(samples[LEVEL.index((t, 0))]) for t in (0, 90, 45))
    ears = [tuple(np.array(EARS[name]) * H)] if EARS[name] else []
    rows, ridge = rows_from_views(front, side, ears, [tuple(np.array(NOSE[name]) * H)], 2, axis=ORIGIN[0])
    p, _ = squareness(rows, oblique, 45, ridge)
    v, tri, _ = known.exported(rows, p, ridge)
    return filled(s, cast(v, tri, s))


def is_ear(s, ears, low, high):
    def test(X):
        turn = np.degrees(np.arctan2(np.abs(X[:, 0]), X[:, 2] - s.centre[2]))
        return (X[:, 1] > ears[0] * s.height) & (X[:, 1] < ears[1] * s.height) & (turn > low) & (turn < high)
    return test if ears else None


def is_nose(s, nose):
    return lambda X: (X[:, 1] > (nose[0] - .02) * s.height) & (X[:, 1] < (nose[1] + .02) * s.height) & (X[:, 2] > s.centre[2]) & (np.abs(X[:, 0]) < .06 * s.height)


# --- measures ----------------------------------------------------------------------

def tilt(s, r):
    """Vertical part of the surface normal on an even grid [turn 0..180 by 5, height 8..92%]."""
    P = s.points(r)[0].reshape(LEVELS, s.width, 3)[:, :AROUND]
    n = np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1))
    n /= np.linalg.norm(n, axis=2, keepdims=True) + 1e-9
    n *= np.sign((n * s.half).sum(2, keepdims=True))
    y = np.linspace(.08, .92, 120) * s.height
    even = np.array([np.interp(y, np.maximum.accumulate(P[:, j, 1]), n[:, j, 1]) for j in range(AROUND)])
    return np.array([np.interp(np.arange(0, 181, 5.), np.degrees(s.round), even[:, k]) for k in range(len(y))])


def bands(s, r, truth=None, ears=(.5, .82)):
    """Horizontal bands on skull, forehead and jaw side, without face features and ears: change of the vertical normal within
    about 10% of height that runs on for about 40 degrees around the head, RMS times 100. With `truth`, only bands it does not have."""
    n = tilt(s, r) - (tilt(s, truth) if truth is not None else 0)
    n = gaussian_filter1d(n, 4, axis=1, mode='reflect')
    n -= gaussian_filter1d(n, 5, axis=0, mode='nearest')
    y, turn = np.linspace(.08, .92, 120)[:, None], np.arange(0, 181, 5.)[None]
    use = ((turn >= 60) | (y < .45)) & ~((y > ears[0] - .03) & (y < ears[1] + .03) & (turn > 40) & (turn < 140))
    return float(np.sqrt((n[use] ** 2).mean()) * 100)


def profile(s, r):
    ok = np.isfinite(r[:, 0])
    a = np.linspace(s.up[0], s.up[-1], 1500)
    q = np.interp(a, s.up[ok], r[ok, 0])
    return np.c_[s.centre[1] - np.cos(a) * q, np.sin(a) * q] / s.height


def score(name, s, r, truth):
    """Percent of height, except bands."""
    ok = np.isfinite(truth)
    P = s.centre + s.half * np.nan_to_num(truth)[..., None]
    ok &= P[..., 1] < .97 * H
    if EARS[name]:
        ok &= ~is_ear(s, EARS[name], 55, 135)(P.reshape(-1, 3)).reshape(ok.shape)
    w = np.maximum(np.sin(s.up), .02)[:, None] * np.gradient(s.round)[None] * ok
    whole = np.where(np.isfinite(truth), truth, r)
    line, true = profile(s, r), profile(s, truth)
    u = true[(true[:, 0] > NOSE[name][0]) & (true[:, 0] < NOSE[name][1])]
    nose = u[(u[:, 1] - np.interp(u[:, 0], u[[0, -1], 0], u[[0, -1], 1])).argmax()]
    u = true[(true[:, 0] > .86) & (true[:, 0] < .985)]
    chin = u[(u[:, 1] + .6 * u[:, 0]).argmax()]
    return {'bands': bands(s, r, whole), 'shape': float((np.abs(r - whole) * w).sum() / w.sum() * 100 / H),
            **{k: float(np.linalg.norm(line - p, axis=1).min() * 100) for k, p in (('nose', nose), ('chin', chin))}}


def solve(name, s, samples, views, smooth, care):
    keys = {'smooth_up': smooth, 'skip': is_ear(s, EARS[name], 55, 135), 'move': 'slide'}
    if care:
        up, turn = feature_smoothing(s, NOSE[name], (smooth, .02))
        keys.update(smooth_up=up, smooth_round=turn, care=is_nose(s, NOSE[name]))
    return fit(s, s.ball(), views, samples, **keys)[0]


def drawings(v, tri, views, seed):
    """Outlines in all views: exact for seed 0, otherwise with drawing errors and angles that are off by about 2 degrees."""
    rng = np.random.default_rng(100 + seed)
    real = views if seed == 0 else [(yaw + rng.normal(0, 2), pitch + (rng.normal(0, 2) if pitch else 0)) for yaw, pitch in views]
    samples = [outline_samples(known.silhouette(v, tri, SHAPE, *view, ORIGIN), 8, ORIGIN) for view in real]
    return [disturb(o, rng) for o in samples] if seed else samples


def one_head(job):
    """All arms on one head and one set of drawings."""
    name, seed = job
    v, tri, s, truth = load(name)
    views = LEVEL + TILTED
    samples = drawings(v, tri, views, seed)
    out = {'rows': score(name, s, by_rows(name, s, samples), truth)}
    for n, label in ((len(LEVEL), 'level'), (len(views), 'level + tilted')):
        for smooth, amount in SMOOTH.items():
            out[f'{smooth}, {label}'] = score(name, s, solve(name, s, samples[:n], views[:n], amount, False), truth)
        r = solve(name, s, samples[:n], views[:n], SMOOTH['proper'], True)
        out[f'proper + nose care, {label}'] = score(name, s, r, truth)
        if n == len(LEVEL):
            points, faces, _ = exported(s, r)
            out['same, read back from its GLB'] = score(name, s, filled(s, cast(points, faces, s)), truth)
    return name, seed, out


# --- the exported file ------------------------------------------------------------------

def write_textured_glb(path, s, r, picture=None, levels=LEVELS, around=72):
    """Closed mesh with normals and UVs, y up, 1 unit = the kept height. The seam column is doubled for the texture."""
    P, n = s.mesh(r, levels, around)
    P[0], n[0] = P[0].mean(0), (0, -1, 0)
    P, n = np.concatenate([P, P[:, :1]], 1), np.concatenate([n, n[:, :1]], 1)
    foot = np.repeat([[[0, s.height, s.centre[2]] if P[-1, :, 1].max() <= s.height else P[-1].mean(0)]], around + 1, 1)
    P, n = np.concatenate([P, foot]), np.concatenate([n, np.repeat([[[0., 1, 0]]], around + 1, 1)])
    uv = np.stack(np.meshgrid(np.arange(around + 1) / around, np.r_[np.arange(levels) / (levels - 1), 1]), -1)
    if hasattr(s, 'texture_place'):
        uv = s.texture_place(np.minimum(np.arange(levels + 1), levels - 1)[:, None], np.arange(around + 1) / around, levels)
    k = np.arange(P.shape[0] * P.shape[1]).reshape(P.shape[:2])
    a, b, c, d = k[:-1, :-1], k[1:, :-1], k[1:, 1:], k[:-1, 1:]
    faces = np.concatenate([np.stack([a, b, c], -1)[:-1].reshape(-1, 3), np.stack([a, c, d], -1)[1:].reshape(-1, 3)])
    flip = np.array([1, -1, 1])
    parts = [((P - [0, 0, s.centre[2]]) * flip / s.height).reshape(-1, 3).astype('<f4'), (n * flip).reshape(-1, 3).astype('<f4'), uv.reshape(-1, 2).astype('<f4'), faces.astype('<u4')]
    if picture is not None:
        b = io.BytesIO()
        picture.save(b, 'JPEG', quality=90)
        parts.append(np.frombuffer(b.getvalue() + b' ' * (-len(b.getvalue()) % 4), np.uint8))
    views, at = [], 0
    for x in parts:
        views.append({'buffer': 0, 'byteOffset': at, 'byteLength': x.nbytes})
        at += x.nbytes
    material = {'pbrMetallicRoughness': {'metallicFactor': 0, 'roughnessFactor': 1}}
    doc = {'asset': {'version': '2.0'}, 'scene': 0, 'scenes': [{'nodes': [0]}], 'nodes': [{'mesh': 0, 'name': 'head'}], 'materials': [material],
           'meshes': [{'primitives': [{'attributes': {'POSITION': 0, 'NORMAL': 1, 'TEXCOORD_0': 2}, 'indices': 3, 'material': 0}]}],
           'buffers': [{'byteLength': at}], 'bufferViews': views,
           'accessors': [{'bufferView': i, 'componentType': t, 'count': x.size if kind == 'SCALAR' else len(x), 'type': kind} for i, (x, t, kind) in enumerate(zip(parts, (5126, 5126, 5126, 5125), ('VEC3', 'VEC3', 'VEC2', 'SCALAR')))]}
    doc['accessors'][0].update(min=parts[0].min(0).tolist(), max=parts[0].max(0).tolist())
    if picture is not None:
        doc.update(images=[{'bufferView': 4, 'mimeType': 'image/jpeg'}], textures=[{'source': 0, 'sampler': 0}],
                   samplers=[{'magFilter': 9729, 'minFilter': 9987, 'wrapS': 10497, 'wrapT': 33071}])  # around the head it repeats; crown and neck must not mix
        material['pbrMetallicRoughness']['baseColorTexture'] = {'index': 0}
    text = json.dumps(doc).encode()
    text += b' ' * (-len(text) % 4)
    body = b''.join(x.tobytes() for x in parts)
    chunks = struct.pack('<I4s', len(text), b'JSON') + text + struct.pack('<I4s', len(body), b'BIN\0') + body
    Path(path).write_bytes(struct.pack('<4sII', b'glTF', 2, 12 + len(chunks)) + chunks)


def exported(s, r, picture=None):
    """Write the file, read it back: points in the coordinates of `s`, triangles, quality report."""
    with tempfile.TemporaryDirectory() as d:
        write_textured_glb(Path(d) / 'head.glb', s, r, picture)
        v, tri = read_glb(Path(d) / 'head.glb')['head/0']
    report = mesh_report(v, tri)
    return v * [1, -1, 1] * s.height + [0, 0, s.centre[2]], tri, {**report, 'clean': bool(is_clean(report))}


# --- our own characters ----------------------------------------------------------------

def surface_from(name, outline, masks, yaw):
    """Fit one surface to frames whose angle and place are roughly known from a first model."""
    height, ears = len(masks[0]), drawn.EARS[name]
    s = HeadSurface(height, float(np.mean(outline(np.array([height * .3]), 90)) * -1))
    samples = [outline_samples(m, height // 62, (-drawn.error(outline, m, name, t)[1], 0)) for m, t in zip(masks, yaw)]
    up, turn = feature_smoothing(s, drawn.NOSE[name], (SMOOTH['proper'], .02))
    r, turned, _, _ = fit(s, s.ball(), [(t, 0) for t in yaw], samples, smooth_up=up, smooth_round=turn, skip=is_ear(s, (ears[0] - .01, ears[1] + .01), 50, 135), care=is_nose(s, drawn.NOSE[name]), move='turn')
    return s, r, turned


def frozen_slide(outline, masks, yaw, name):
    """Place of the turning axis in the picture, from these frames only: one constant and one circle for the whole film."""
    A = np.c_[np.ones(len(yaw)), np.sin(np.radians(yaw)), np.cos(np.radians(yaw))]
    found = np.linalg.lstsq(A, [drawn.error(outline, m, name, t)[1] for m, t in zip(masks, yaw)], rcond=None)[0]
    return lambda t: float(found @ [1, np.sin(np.radians(t)), np.cos(np.radians(t))])


def apart(outline, mask, name, yaw, slide):
    """Mean sideways distance in % of height with nothing moved afterwards: without ear rows, and on the whole outline."""
    H = len(mask)
    y = np.arange(3, H - 2)
    (L, R), (a, b) = mask_extents(mask, y), outline(y, yaw)
    d = np.abs(np.r_[a - slide - L, b - slide - R]) * 100 / H
    left, right = drawn.without_ears(y / H, yaw, name)
    ok = np.isfinite(d)
    return float(d[ok & (np.r_[left, right] > 0)].mean()), float(d[ok].mean())


def of_mesh(v, tri):
    """Outline of the triangles of a file, drawn as a picture and measured like a drawing."""
    def at(y, yaw):
        m = known.silhouette(v, tri, (int(v[:, 1].max()) + 2, 1600), yaw, 0, (800, 0))
        L, R = mask_extents(m, y)
        ok = np.isfinite(L)
        return np.interp(y, y[ok], L[ok]) - 800, np.interp(y, y[ok], R[ok]) - 800
    return at


def character(name):
    """The video head of e3 solved as one surface. For the check, everything is taken from the first half turn only."""
    frames, rough = drawn.sequence(name)
    masks = [drawn.film(name)[i]['mask'] for i in frames]
    half = len(frames) // 2 + 1
    near45 = int(np.argmin(np.abs(np.abs(rough[:half]) - 45)))
    profile = drawn.film(name)[drawn.VIDEOS[name]['profile']]['mask']
    rows, ridge, p = drawn.three(masks[0], profile[:, ::-1] if rough[1] < 0 and name != 'Manju' else profile, masks[near45] if rough[near45] > 0 else masks[near45][:, ::-1], name)

    def simple(y, yaw):
        return extents(rows, y, yaw, p, ridge)
    free = drawn.Free(name, len(masks[0]))
    first = drawn.track(simple, masks[:half], rough[:half], name)
    q, yaw = free.fit(free.start(rows, ridge, p), masks[:half], first)
    s, r, turned = surface_from(name, free.outline(q), masks[:half], yaw)
    v, tri, _ = exported(s, r)
    numbers = {}
    for label, outline, angles in (('three frames', simple, first), ('rows', free.outline(q), yaw), ('surface', outline_of(s, r), turned), ('surface, from its GLB', of_mesh(v, tri), turned)):
        slide = frozen_slide(outline, masks[:half], angles, name)
        fixed = [apart(outline, masks[i], name, rough[i], slide(rough[i])) for i in range(half, len(frames))]
        moved = [drawn.best_yaw(outline, masks[i], name, rough[i])[0] for i in range(half, len(frames))]
        numbers[label] = {'angle and slide fitted per frame': round(float(np.mean(moved)), 2), 'camera frozen': round(float(np.mean(fixed, 0)[0]), 2), 'camera frozen, ears included': round(float(np.mean(fixed, 0)[1]), 2)}
    old = drawn.from_video(name)
    s, r, turned = surface_from(name, free.outline(old['q']), masks, old['yaw'])
    head = Painted(name, old, s, r)
    _, _, report = exported(s, r, head.texture())
    return name, {'model': old, 'surface': (s, r, turned), 'numbers': {'second half turn': numbers, 'file': {k: report[k] for k in ('vertices', 'triangles', 'openEdges', 'selfCrossings', 'clean')}}}


def outline_of(s, r):
    """Left and right edge at heights y, as `drawn.error` wants them."""
    P, _ = s.points(r)

    def at(y, yaw):
        right, _, _ = axes(yaw, 0)
        found = outer_points(P @ right, P[:, 1], s.edges, y)
        return tuple(np.interp(y, y[ok], e[ok]) for e in (found[:, 0], found[:, 3]) for ok in [np.isfinite(e)])
    return at


def render(s, r, yaw, size=230):
    """Plain clay picture with the light and scale of `drawn.Head.render`."""
    P, n = s.mesh(r)
    head = drawn.Head.__new__(drawn.Head)
    head.H, head.x, head.y, head.z, head.normal = s.height, P[..., 0], P[..., 1], P[..., 2], n * [1, -1, 1]
    return head.render(yaw, size, colour=False)


def example(name, seed=1):
    """Surfaces to look at for one set of drawings with errors: true head, row method, weak and proper smoothing."""
    v, tri, s, truth = load(name)
    samples = drawings(v, tri, LEVEL, seed)
    weak, proper = solve(name, s, samples, LEVEL, SMOOTH['weak'], False), solve(name, s, samples, LEVEL, SMOOTH['proper'], True)
    return s, {'true head': filled(s, truth.copy()), 'rows': by_rows(name, s, samples), 'weak smoothing': weak, 'proper + nose care': proper}


class Painted(drawn.Head):
    """The new surface with the unchanged painting of e3, so its paint defects are still there."""
    def __init__(self, name, model, s, r):
        self.name, self.source, self.model, self.H = name, 'video', model, s.height
        P, n = s.mesh(r)
        self.x, self.y, self.z, self.normal = P[..., 0], P[..., 1], P[..., 2], n * [1, -1, 1]
        self.outline = outline_of(s, r)
        self.colour = self.paint()

    def texture(self):
        c = np.concatenate([self.colour, self.colour[:, :1]], 1)
        return Image.fromarray(np.clip(c, 0, 255).astype(np.uint8)).resize((1024, 512), Image.LANCZOS)


def average(runs, name, arm, noisy=True):
    rows = [o[arm] for n, seed, o in runs if n == name and (seed > 0) == noisy]
    return {k: round(float(np.mean([x[k] for x in rows])), 2) for k in rows[0]}


def run(seeds=5):
    with Pool(4) as pool:
        runs = pool.map(one_head, [(n, k) for k in range(seeds + 1) for n in EARS], chunksize=1)
        people = dict(pool.map(character, CHARACTERS, chunksize=1))
    result = {'known heads': {n: {kind: {arm: average(runs, n, arm, kind == 'drawing errors') for arm in runs[0][2]} for kind in ('exact outlines', 'drawing errors')} for n in EARS},
              'characters': {n: p['numbers'] for n, p in people.items()}}
    return people, result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run()[1], indent=1) + '\n')
