"""Real ears for computed heads: grown from one traced side picture, against painted, flat and pushed-in ears.

Known heads: two sample heads whose own ears are the truth. Own characters: Pilot, Manju and Willow, scored on film frames
that were used for neither the ear nor the paint. Every head is written to a GLB, and that file is read back, checked and drawn.

    python run.py --output result.json [--files FOLDER]    (about four minutes on four cores)
"""
import argparse
import importlib.util
import io
import json
import os
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')  # four workers with four threads each are far slower
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
spec = importlib.util.spec_from_file_location('q10_e4', ROOT / 'researches/Q10/e4/run.py')
paint = sys.modules.setdefault('q10_e4', importlib.util.module_from_spec(spec))
if not hasattr(paint, 'textured'):
    spec.loader.exec_module(paint)
from ear_paint import ear_offset, without_ears, write_head  # noqa: E402
from ear_shell import Style, add_ears, ear_rings, inside_loop, side_of  # noqa: E402
from mesh_report import is_clean, mesh_report, read_glb  # noqa: E402
from outline_surface import drawn_line, feature_smoothing, fit, outline_samples  # noqa: E402
from topology_gate import GLB  # noqa: E402

shape, drawn, known = paint.shape, paint.drawn, paint.known
MARKS = json.loads((HERE / 'marks.json').read_text())
SAMPLES, H = ('Seed-san', 'pixiv sample'), 500
FLAT = Style(roll=0, hollow=0, bowl=0)
VARIANTS = {'grown, half as deep': Style(bowl=.065, hollow=.02), 'grown, narrow root': Style(root_width=.5), 'grown, wide root': Style(root_width=.8)}
# yaw, pitch and the outline edge (1 right, -1 left) that shows the ear; none of them was used to make it
VIEWS = [(20, 0, 1), (30, 0, 1), (45, 0, 1), (135, 0, -1), (150, 0, -1), (165, 0, -1), (180, 0, -1), (0, 25, 1), (0, -25, 1), (45, 25, 1), (180, 25, -1)]


# --- heads and ears --------------------------------------------------------------------------

def triangles(s, r):
    """The head of Q7/e4 as one welded mesh."""
    v, tri, _ = shape.exported(s, r)
    v, weld = np.unique(np.round(v, 4), axis=0, return_inverse=True)
    tri = weld.reshape(-1)[tri]
    return v, tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])]


def with_cheek(name, s, r, views, samples, copies, ears, nose, low=55):
    """Fit again from `r`, now with the cheek line of the front picture where the ear hides the edge of the head."""
    up, turn = feature_smoothing(s, nose, (shape.SMOOTH['proper'], .02))
    return fit(s, r, [*views, *[(0, 0)] * copies], [*samples, *[drawn_line(MARKS[name]['cheek'])] * copies], smooth_up=up, smooth_round=turn,
               skip=shape.is_ear(s, ears, low, 135), care=shape.is_nose(s, nose), move='slide')[0]


def pushed_in(outer, v, tri, reach, levels=24, around=64):
    """The ear of base/model/auricle.ts (`earField`, sizes from the traced outline, other numbers of its Pilot profile) as a closed
    body that is only pushed into the head. Its field is solved for x, so no marching cubes are needed."""
    (top, back), (bottom, front) = outer.min(0), outer.max(0)
    height, width, cy, cz = (bottom - top) / 2, (front - back) / 2, (top + bottom) / 2, (front + back) / 2
    depth, helix, cup_depth, taper = .105 * height, .09 * height, .12 * height, .18
    y = np.linspace(cy - .7 * height, cy + .7 * height, 9)
    face = side_of(v, tri, np.c_[y, np.full(9, front)])
    far = np.maximum(reach(y) - 1.14 * depth - helix, face)
    flare, x0, tilt = (far - face).mean() / (2 * width), ((far + face) / 2).mean(), np.polyfit(cy - y, (far + face) / 2, 1)[0]
    angle = np.arange(around) / around * 2 * np.pi
    c, d, h = np.cos(angle), np.sin(angle), height - depth

    def parts(l):
        up = l * d * h
        q = np.clip(up / height, -1, 1)
        lobe = np.maximum(0, -q)
        w = width * (1 + .11 * q - taper * lobe ** 2) - depth
        return up, w, lobe, np.maximum(0, l * (l - 1) / np.maximum(np.hypot(l * c / w, l * d / h), 1e-9))
    low, high = np.ones(around), np.full(around, 2.)
    for _ in range(40):
        middle = (low + high) / 2
        out = parts(middle)[3] > depth
        low, high = np.where(out, low, middle), np.where(out, middle, high)
    sides = []
    for sign in (1, -1):
        rings = []
        for t in np.sin(np.linspace(0, np.pi / 2, levels + 1))[1:]:
            l = low * t
            up, w, lobe, rim = parts(l)
            ridge = helix * np.exp(-(l - .8) ** 2 / .038) * (1 - .5 * lobe)
            cup = cup_depth * np.exp(-((l * c + .1) ** 2 + (l * d - .04) ** 2) / .22)
            x = x0 - flare * l * c * w + tilt * up + ridge - cup + sign * 1.14 * np.sqrt(np.maximum(depth ** 2 - rim ** 2, 0))
            rings.append(np.stack([x, cy - up, cz + l * c * w], 1))
        sides.append(np.array(rings))
    sides[1][-1] = sides[0][-1]
    points = np.concatenate([*(np.r_[q.reshape(-1, 3), q[0].mean(0)[None]] for q in sides)])
    faces, n = [], levels * around + 1
    for side in (0, 1):
        k = side * n + np.arange(levels * around).reshape(levels, around)
        a, b, e, f = k[:-1], np.roll(k, -1, 1)[:-1], np.roll(k, -1, 1)[1:], k[1:]
        some = np.concatenate([np.stack(q, -1).reshape(-1, 3) for q in ((a, b, e), (a, e, f), (np.full(around, side * n + n - 1), np.roll(k[0], -1), k[0]))])
        faces.append(some[:, ::-1] if side else some)
    points, weld = np.unique(points, axis=0, return_inverse=True)
    faces = weld.reshape(-1)[np.concatenate(faces)]
    return points, faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])]


def grown(v, tri, loops, reach, style=Style()):
    return add_ears(v, tri, lambda a, b: ear_rings(a, b, *loops, reach, style))


def arms(v, tri, loops, reach):
    p, f = pushed_in(loops[0], v, tri, reach)
    n = len(v)
    return {'painted only': (v, tri), 'flat plate, same outline': grown(v, tri, loops, reach, FLAT)[:2],
            'auricle.ts shape, pushed in': (np.concatenate([v, p, p * [-1, 1, 1]]), np.concatenate([tri, f + n, f[:, ::-1] + n + len(p)])),
            'grown from the head': grown(v, tri, loops, reach)[:2]}


# --- measures --------------------------------------------------------------------------------

def edge(v, tri, yaw, rows, sign, pitch=0):
    """Outermost column of the mesh on one side of the picture at each row."""
    right, down, _ = paint.axes(yaw, pitch)
    u, w = v @ right + 500, v @ down + 200
    im = Image.new('1', (1000, 900))
    d = ImageDraw.Draw(im)
    a, b = u[tri], w[tri]
    keep = (b.max(1) > rows[0] + 190) & (b.min(1) < rows[-1] + 210)
    for x, y in zip(a[keep].tolist(), b[keep].tolist()):
        d.polygon(list(zip(x, y)), fill=1)
    m = np.asarray(im)[(rows + 200).astype(int)]
    return np.where(m.any(1), (m.shape[1] - m[:, ::-1].argmax(1) if sign > 0 else m.argmax(1)) - 500., np.nan)


def cloud(v, tri, gap=1.2):
    """Points on all triangles, at most `gap` apart."""
    p, out = v[tri], []
    n = np.ceil(np.linalg.norm(p - np.roll(p, 1, 1), axis=2).max(1) / gap).astype(int).clip(1, 60)
    for m in np.unique(n):
        i, j = np.meshgrid(np.arange(m + 1), np.arange(m + 1), indexing='ij')
        w = np.stack([i, j, m - i - j], -1)[i + j <= m] / m
        out.append(np.einsum('ab,tbc->tac', w, p[n == m]).reshape(-1, 3))
    return np.concatenate(out)


def written(path, v, tri, part, s, colour, side, outer):
    """Write the file and read it back: report and what a viewer sees."""
    write_head(path, v, tri, part, s, colour, side, outer)
    points, faces = read_glb(path)['head/0']
    report = mesh_report(points, faces)
    g = GLB(path)
    at = g.doc['meshes'][0]['primitives'][0]['attributes']
    view = g.doc['bufferViews'][g.doc['images'][0]['bufferView']]
    texture = np.asarray(Image.open(io.BytesIO(bytes(g.bin[view['byteOffset']:view['byteOffset'] + view['byteLength']]))).convert('RGB'))
    data = {'v': points * [1, -1, 1] * s.height + [0, 0, s.centre[2]], 'tri': faces, 'normal': np.array(g.values(at['NORMAL'])) * [1, -1, 1], 'uv': np.array(g.values(at['TEXCOORD_0'])), 'texture': texture}
    return {**{k: report[k] for k in ('triangles', 'openEdges', 'overSharedEdges', 'wronglyTurnedEdges', 'zeroArea', 'folds', 'selfCrossings')}, 'clean': bool(is_clean(report))}, data


def draw(mesh, yaw, height, size=260, pitch=0, at=None, zoom=1., clay=False):
    """Plain picture of a mesh: nearest surface per pixel, texture or grey clay. `at` is the point in the middle."""
    v, tri, S = mesh['v'], mesh['tri'], 2 * size
    right, down, viewer = paint.axes(yaw, pitch)
    at = np.array([0, height / 2, (v[:, 2].min() + v[:, 2].max()) / 2]) if at is None else np.asarray(at, float)
    q = (v - at) @ np.array([right, down, viewer]).T
    k = S * zoom / (1.12 * height)
    q[:, :2] = q[:, :2] * k + S / 2
    if 'normal' in mesh:
        normal = mesh['normal']
    else:
        across, normal = np.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]]), np.zeros_like(v)
        for c in range(3):
            np.add.at(normal, tri[:, c], across)
        normal *= np.sign((normal * (v - v.mean(0))).sum())
    normal = normal / (np.linalg.norm(normal, axis=1, keepdims=True) + 1e-12) @ np.array([right, down, viewer]).T
    value = np.concatenate([normal, mesh.get('uv', np.zeros((len(v), 2)))], 1)
    deep, out = np.full((S, S), -np.inf), np.zeros((S, S, 5))
    p = q[tri]
    area = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 1, 1] - p[:, 0, 1]) * (p[:, 2, 0] - p[:, 0, 0])
    lo, hi = np.floor(p[..., :2].min(1)).astype(int).clip(0), np.ceil(p[..., :2].max(1)).astype(int).clip(max=S - 1)
    for i in np.flatnonzero((np.abs(area) > 1e-9) & (lo < hi + 1).all(1)):
        (x0, y0), (x1, y1), a = lo[i], hi[i], p[i]
        x, y = np.arange(x0, x1 + 1)[None] + .5, np.arange(y0, y1 + 1)[:, None] + .5
        m = ((x - a[0, 0]) * (a[2, 1] - a[0, 1]) - (y - a[0, 1]) * (a[2, 0] - a[0, 0])) / area[i]
        n = ((a[1, 0] - a[0, 0]) * (y - a[0, 1]) - (a[1, 1] - a[0, 1]) * (x - a[0, 0])) / area[i]
        z = a[0, 2] * (1 - m - n) + a[1, 2] * m + a[2, 2] * n
        some = deep[y0:y1 + 1, x0:x1 + 1]
        hit = (m >= 0) & (n >= 0) & (m + n <= 1) & (z > some)
        some[hit] = z[hit]
        w = np.stack([1 - m - n, m, n], -1)[hit]
        out[y0:y1 + 1, x0:x1 + 1][hit] = w @ value[tri[i]]
    if clay or 'texture' not in mesh:
        light = out[..., :3] / (np.linalg.norm(out[..., :3], axis=-1, keepdims=True) + 1e-9)
        c = np.array([232, 218, 206]) * (.42 + .58 * np.clip(light @ [-.4, -.45, .8], 0, 1))[..., None]
    else:
        t = mesh['texture']
        c = t[(out[..., 4] * t.shape[0]).astype(int).clip(0, t.shape[0] - 1), (out[..., 3] * t.shape[1]).astype(int).clip(0, t.shape[1] - 1)]
    return Image.fromarray(np.where(np.isfinite(deep)[..., None], c, 255).astype(np.uint8)).resize((size, size), Image.LANCZOS)


def rounded(x):
    return {k: rounded(v) for k, v in x.items()} if isinstance(x, dict) else round(float(x), 2)


# --- heads with a true ear -------------------------------------------------------------------

def true_head(name):
    """The sample, its computed head as in Q7/e4, and the same head fitted again with the cheek line."""
    v, tri, s, truth = shape.load(name)
    samples = shape.drawings(v, tri, shape.LEVEL, 0)
    first = shape.solve(name, s, samples, shape.LEVEL, shape.SMOOTH['proper'], True)
    second = with_cheek(name, s, first, shape.LEVEL, samples, 2, shape.EARS[name], shape.NOSE[name])
    return v, tri, s, {'as computed': first, 'with cheek line': second}, {k: shape.score(name, s, r, truth) for k, r in (('as computed', first), ('with cheek line', second))}


def known_head(name):
    v, tri, s, heads, scores = true_head(name)
    loops = [np.array(MARKS[name][k]) for k in ('outer', 'hollow', 'bowl')]
    outer = loops[0]
    size, (y0, z0) = np.ptp(outer[:, 0]), outer.mean(0)
    rows = np.arange(3, 497)
    left, right = shape.mask_extents(known.silhouette(v, tri, (520, 900), 0, 0, (450, 0)), rows)

    def reach(y):
        return np.interp(y, rows, (right - left) / 2)

    def ear(p):  # the ear, and with it the skin the ear hides
        return p[(p[:, 0] > 100) & inside_loop(p[:, 1:], outer)]
    true_points = cloud(v, tri)
    true_ear, tree = ear(true_points), cKDTree(true_points)
    levels = {(yaw, pitch): np.arange(outer[:, 0].min(), outer[:, 0].max(), 3) * np.cos(np.radians(pitch))
              + (np.sin(np.radians(yaw)) * .36 * H + np.cos(np.radians(yaw)) * z0) * np.sin(np.radians(pitch)) for yaw, pitch, _ in VIEWS}
    true_edge = {(yaw, pitch): edge(v, tri, yaw, levels[yaw, pitch], sign, pitch) for yaw, pitch, sign in VIEWS}
    out, clean, boards = {}, {}, {}
    close = {'at': [150, y0, z0], 'zoom': 3.2}
    looks = [(0, {}), (45, {}), (135, {}), (180, {}), (0, close), (45, close), (90, close), (135, close)]
    boards['true head'] = [draw({'v': v, 'tri': tri}, yaw, H, **o) for yaw, o in looks]
    for label, r in heads.items():
        base = triangles(s, r)
        made = arms(*base, loops, reach)
        if label == 'with cheek line':
            made.update({k: grown(*base, loops, reach, style)[:2] for k, style in VARIANTS.items()})
        out[label] = {}
        for arm, (p, f) in made.items():
            points = cloud(p, f)
            off = [np.nanmean(np.abs(edge(p, f, yaw, levels[yaw, pitch], sign, pitch) - true_edge[yaw, pitch])) for yaw, pitch, sign in VIEWS]
            out[label][arm] = {k: 100 / size * x for k, x in (('true ear to model', cKDTree(points).query(true_ear)[0].mean()), ('model ear to true', tree.query(ear(points))[0].mean()), ('outline, new views', np.mean(off)))}
            if label == 'with cheek line' and arm in list(made)[1:4]:
                boards[arm] = [draw({'v': p, 'tri': f}, yaw, H, **o) for yaw, o in looks]
        report = mesh_report(made['grown from the head'][0] * [1, -1, 1], made['grown from the head'][1])
        clean[label] = {k: report[k] for k in ('triangles', 'openEdges', 'folds', 'selfCrossings')}
    rest = {k: {q: x[q] for q in ('shape', 'nose', 'chin')} for k, x in scores.items()}
    return name, {'ear': rounded(out), 'head without ears': rounded(rest), 'mesh': clean}, boards


# --- our own characters ----------------------------------------------------------------------

def upright(mask, name):
    """Half width of the front picture at height y. A tilted head has one ear higher; both are moved to the same height first."""
    y = np.arange(3, len(mask) - 3)
    left, right = (gaussian_filter1d(e, 1.5) for e in shape.mask_extents(mask, y))
    ears = (y > drawn.EARS[name][0] * len(mask)) & (y < drawn.EARS[name][1] * len(mask))

    def pair(k):
        return np.interp(y + k, y, left), np.interp(y - k, y, right)
    shift = min(np.arange(-15, 15.1, .5), key=lambda k: np.std(np.add(*pair(k))[ears]))
    a, b = pair(shift)
    return lambda q: np.interp(q, y, (b - a) / 2)


def character(job):
    name, folder = job
    s, first, yaw = paint.surface(name)
    frames, film, video, marks = drawn.sequence(name)[0], drawn.film(name), drawn.VIDEOS[name], MARKS[name]
    masks, ears = [film[i]['mask'] for i in frames], drawn.EARS[name]
    old = shape.outline_of(s, first)
    samples = [outline_samples(m, s.height // 62, (-drawn.error(old, m, name, t)[1], 0)) for m, t in zip(masks, yaw)]
    r = with_cheek(name, s, first, [(t, 0) for t in yaw], samples, 3, (ears[0] - .01, ears[1] + .01), drawn.NOSE[name], 50)
    outline = shape.outline_of(s, r)
    pictures = {t: (film[f]['rgb'], film[f]['mask'], drawn.error(outline, film[f]['mask'], name, t)[1]) for t, f in video['colour'].items()}
    assert video['colour'][90] == marks['frame']
    rgb, mask, slide = pictures[90]
    loops = [np.array([(y, -(x + slide)) for x, y in marks[k]]) for k in ('outer', 'hollow', 'bowl')]
    reach, size = upright(pictures[0][1], name), np.ptp(loops[0][:, 0])
    base = triangles(s, r)
    made = arms(*base, loops, reach)

    used, rows, off, turns = set(video['colour'].values()), np.arange(loops[0][:, 0].min(), loops[0][:, 0].max(), 3).round(), {k: [] for k in made}, []
    for f, t, m in zip(frames, yaw, masks):
        turn = (t + 180) % 360 - 180
        if f in used or 66 <= abs(turn) <= 120:  # the ear lies inside the outline
            continue
        move, (left, right) = drawn.error(outline, m, name, t)[1], shape.mask_extents(m, rows)
        turns.append(abs(turn))
        for arm, (p, q) in made.items():
            e = [np.abs(edge(p, q, t, rows, sign) - move - real) for sign, real in ((1, right), (-1, left)) if (sign > 0) == (turn >= 0) or abs(turn) < 28 or abs(turn) > 152]
            off[arm].append(100 / size * np.nanmean(e))
    turns = np.array(turns)
    groups = {'all frames': turns >= 0, 'front, up to 28°': turns < 28, '28 to 66°': (turns >= 28) & (turns <= 66), '120 to 152°': (turns > 66) & (turns <= 152), 'back, from 152°': turns > 152}
    scores = {arm: {k: np.mean(np.array(x)[use]) for k, use in groups.items() if use.any()} for arm, x in off.items()}

    grid = paint.Grid(s, r)
    colour = grid.painted(pictures, ears[1] + .02)
    offset = ear_offset(loops[0], pictures[270][0], s.height, pictures[270][2])
    clean = without_ears(colour, grid.x, grid.y, grid.z, loops[0], offset)
    v, tri, part = grown(*base, loops, reach)
    with tempfile.TemporaryDirectory() as d:
        d = Path(folder or d)
        report, mesh = written(d / f'{name}-ears.glb', v, tri, part, s, clean, (rgb, slide), loops[0])
        bare, flat = written(d / f'{name}-painted-ears.glb', *base, np.full(len(base[0]), -1), s, colour, (rgb, slide), loops[0])
        weight = (d / f'{name}-ears.glb').stat().st_size
    boards = {'film': [], 'painted only': [], 'grown from the head': [], 'clay': [], 'close': []}
    middle = [.36 * s.height, *loops[0].mean(0)]
    for t in (0, 45 if name != 'Manju' else 315, 90, 135, 180, 270):
        k = int(np.argmin(np.abs((np.array(yaw) - t + 180) % 360 - 180)))
        d = film[frames[k]]
        boards['film'].append(drawn.crop(d['rgb'], d['mask'], 260))
        boards['painted only'].append(draw(flat, yaw[k], s.height))
        boards['grown from the head'].append(draw(mesh, yaw[k], s.height))
        boards['clay'].append(draw(mesh, yaw[k], s.height, clay=True))
    for t in (0, 45, 90, 135, 180):
        boards['close'].append(draw(mesh, t, s.height, at=middle, zoom=3.2, clay=True))
    beside = np.linspace(*np.sort(np.array(marks['cheek'])[:, 1])[[0, -1]], 20)
    drawn_width = np.interp(beside, *np.array(sorted((y, 2 * x) for x, y in marks['cheek'])).T).mean()
    width = {k: 100 * (np.subtract(*o(beside, 0)[::-1]).mean() / drawn_width - 1) for k, o in (('as computed', old), ('with cheek line', outline))}
    rest = {k: np.mean([drawn.error(o, m, name, t)[0] for m, t in zip(masks, yaw)]) for k, o in (('as computed', old), ('with cheek line', outline))}
    return name, {'frames checked': len(turns), 'ear outline': rounded(scores), 'head outline without ears': rounded(rest), 'too wide beside the ears, % of the drawn width': rounded(width),
                  'file': {**report, 'kilobytes': round(weight / 1024)}, 'file with painted ears': {k: bare[k] for k in ('triangles', 'clean')}}, boards


def task(job):
    return known_head(job) if isinstance(job, str) else character(job)


def run(folder=None):
    jobs = [*((n, folder) for n in shape.CHARACTERS), *SAMPLES]
    with Pool(4) as pool:
        done = pool.map(task, jobs, chunksize=1)
    result = {'known heads': {n: d for n, d, _ in done if n in SAMPLES}, 'characters': {n: d for n, d, _ in done if n not in SAMPLES}}
    return {n: x for n, _, x in done}, result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--files', help='keep the GLB files here')
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.files)[1], indent=1) + '\n')
