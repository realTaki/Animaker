"""Q2/e14, second part: can somebody else do it? The one-command tool on complete heads, and how much careless marks cost.

    python researches/Q2/e14/tracing.py --output researches/Q2/e14/tracing.json [--files DIR]

1. `base/fit/ears_from_pictures.py` from end to end on two sample heads with known ears: grey pictures of the true head, the
   computed head as a GLB, marks as an agent would write them.
2. The same marks with fewer points, unsteady points, a moved or resized outline, and a wrong width in the front picture.
3. The tool on the heads of Q2/e15 and Q2/e16 with neck, eye and mouth openings, fitted with the cheek line. Willow a second time
   from the other side picture, traced again without looking at the first tracing.

--files keeps pictures, marks and GLB files; each folder is an example of what the tool needs. About five minutes on four cores.
"""
import argparse
import importlib.util
import json
import os
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as first  # noqa: E402

spec = importlib.util.spec_from_file_location('openings', HERE.parent / 'e16/run.py')
openings = sys.modules.setdefault('openings', importlib.util.module_from_spec(spec))
if not hasattr(openings, 'open_head'):
    spec.loader.exec_module(openings)
from ears_from_pictures import make  # noqa: E402
from glb_tiles import render  # noqa: E402

EXAMPLES = json.loads((HERE / 'examples.json').read_text())
SIZE = 900  # of the grey pictures
SEEDS = 6


def even(loop, count):
    """The same closed loop with `count` points at even distances."""
    p = np.r_[loop, loop[:1]]
    at = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    t = np.linspace(0, at[-1], count, endpoint=False)
    return np.stack([np.interp(t, at, p[:, k]) for k in (0, 1)], 1)


def careless(loops, size):
    """Name -> list of (loops, factor on how far the ear stands out)."""
    middle = loops[0].mean(0)
    out = {'as traced': [(loops, 1)]}
    for n in (16, 12, 8, 6):
        out[f'{n} points on the outer loop'] = [([even(loops[0], n), even(loops[1], max(6, round(.8 * n))), even(loops[2], max(5, round(.6 * n)))], 1)]
    for e in (1, 2, 4):
        out[f'every point off by about {e}% of the ear height'] = [([p + np.random.default_rng(k).normal(0, e / 100 * size / np.sqrt(2), p.shape) for p in loops], 1) for k in range(SEEDS)]
    out['ear 5% of its height too far back'] = [([p - [0, .05 * size] for p in loops], 1)]
    out['ear 10% too large'] = [([middle + (p - middle) * 1.1 for p in loops], 1)]
    out['stands out 25% less than drawn'] = [(loops, .75)]
    out['stands out 25% more than drawn'] = [(loops, 1.25)]
    return out


def sample(job):
    """A head with a true ear: cost of careless marks, and the tool from pictures to file."""
    name, folder = job
    v, tri, s, heads, _ = first.true_head(name)
    loops = [np.array(first.MARKS[name][k]) for k in ('outer', 'hollow', 'bowl')]
    outer, H = loops[0], first.H
    size, rows = np.ptp(outer[:, 0]), np.arange(3, 497)
    left, right = first.shape.mask_extents(first.known.silhouette(v, tri, (520, 900), 0, 0, (450, 0)), rows)
    points = first.cloud(v, tri)

    def ear(p):
        return p[(p[:, 0] > 100) & first.inside_loop(p[:, 1:], outer)]
    true_ear, tree = ear(points), cKDTree(points)

    def off(p, f):
        q = first.cloud(p, f)
        return [100 / size * cKDTree(q).query(true_ear)[0].mean(), 100 / size * tree.query(ear(q))[0].mean()]
    base = first.triangles(s, heads['with cheek line'])
    beside = np.interp(rows, *np.array(sorted((y, x) for x, y in first.MARKS[name]['cheek'])).T)
    scores = {}
    for label, tries in careless(loops, size).items():
        some = []
        for marks, factor in tries:
            out = (right - left) / 2
            out = np.where(factor == 1, out, beside + factor * (out - beside))
            p, f, _ = first.grown(*base, marks, lambda y, out=out: np.interp(y, rows, out))
            r = first.mesh_report(p * [1, -1, 1], f)
            some.append([*off(p, f), r['folds'] + r['selfCrossings'] + r['openEdges']])
        some = np.array(some)
        scores[label] = {'true ear to model': some[:, 0].mean(), 'model ear to true': some[:, 1].mean(), 'worst': some[:, :2].max(), 'tries with folds or crossings': (some[:, 2] > 0).sum(), 'tries': len(some)}

    # the tool: grey pictures of the true head, marks in their pixels, the computed head as a plain file
    folder = Path(folder) / name
    folder.mkdir(parents=True, exist_ok=True)
    k, middle = SIZE / (1.12 * H), (v[:, 2].min() + v[:, 2].max()) / 2
    for look, yaw in (('front', 0), ('side', 90)):
        first.draw({'v': v, 'tri': tri}, yaw, H, size=SIZE, clay=True).save(folder / f'{look}.png')

    def spot(across, y):
        return np.stack([np.asarray(across) * k + SIZE / 2, (np.asarray(y) - H / 2) * k + SIZE / 2], -1).round(1).tolist()
    nose, back = v[v[:, 2].argmax()], v[v[:, 2].argmin()]
    marks = {'side': {'picture': 'side.png', 'crown': spot(0, 0), 'chin': spot(0, H), 'nose': spot(middle - nose[2], nose[1]), 'back': spot(middle - back[2], back[1]),
                      **{q: spot(middle - p[:, 1], p[:, 0]) for q, p in zip(('outer', 'hollow', 'bowl'), loops)}},
             'front': {'picture': 'front.png', 'crown': spot(0, 0), 'chin': spot(0, H), 'cheek': spot(*np.array(first.MARKS[name]['cheek']).T)}, 'painted_ears': False}
    (folder / 'marks.json').write_text(json.dumps(marks, indent=1))
    first.shape.write_textured_glb(folder / 'head.glb', s, heads['with cheek line'], None)
    checks, report = make(folder / 'marks.json', folder / 'head.glb', folder / 'check.png', folder / 'head-with-ears.glb')
    p, f = first.read_glb(folder / 'head-with-ears.glb')['head/0']
    p = p * [1, -1, 1]
    p = (p - [0, p[:, 1].min(), 0]) * H / np.ptp(p[:, 1])
    p[:, 2] += s.centre[2]
    a, b = off(p, f)
    tool = {'true ear to model': a, 'model ear to true': b, 'marks to look at': sum(not ok for ok, _ in checks), 'faults': sum(y for q, (_, y) in report.items() if q != 'triangles')}
    return name, {'careless marks': first.rounded(scores), 'tool': first.rounded(tool)}, {'check': Image.open(folder / 'check.png').copy()}


def complete_head(name, path, cheek):
    """Head of Q2/e15 with the openings of Q2/e16, with or without the cheek line in the fit."""
    neck, plain = openings.neck, openings.neck.fit
    line = [first.drawn_line(first.MARKS[name]['cheek'])] * 3

    def fitted(s, start, views, samples, **keys):
        r, yaws, *rest = plain(s, start, [*views, *[(0, 0)] * 3], [*samples, *line], **keys)
        return r, yaws[:-3], *rest
    neck.fit = fitted if cheek else plain
    try:
        model, picture, front, slide, _ = openings.make(name)
    finally:
        neck.fit = plain
    eyes, mouth = openings.traced(name, front, slide, model.height)
    grid = openings.GRID
    parts, _ = openings.open_head(model.mesh(*grid)[0], model.height, eyes, mouth, front, slide, lambda row, turn: model.texture_place(row, turn, grid[0], neck.PAINTED))
    openings.write_glb(path, parts, model.height, model.s.centre[2], picture)


def character(job):
    name, folder = job
    folder = Path(folder) / name
    folder.mkdir(parents=True, exist_ok=True)
    film, colour = first.drawn.film(name), first.drawn.VIDEOS[name]['colour']
    for look, yaw in (('front', 0), ('side', 90), ('other', 270)):
        Image.fromarray(np.ascontiguousarray(film[colour[yaw]]['rgb'])).save(folder / f'{look}.png')
    out, boards, ears = {}, {}, {}
    for label, cheek in (('head as in e16', False), ('with cheek line', True)):
        complete_head(name, folder / f'{label}.glb', cheek)
        for who, marks in EXAMPLES[name].items():
            if not cheek and who != 'first tracing':
                continue
            (folder / f'{who}.json').write_text(json.dumps(marks, indent=1))
            stem = f'{label}, {who}'
            checks, report = make(folder / f'{who}.json', folder / f'{label}.glb', folder / f'{stem}, check.png', folder / f'{stem}, ears.glb')
            out[stem] = {'to look at': [text for ok, text in checks if not ok], 'before and after': report}
            if cheek:
                boards[who] = {'check': Image.open(folder / f'{stem}, check.png').copy(), 'file': folder / f'{stem}, ears.glb'}
                p, f = first.read_glb(folder / f'{stem}, ears.glb')['head/0']
                ears[who] = first.cloud(p * 500, f)
    if len(ears) == 2:
        a, b = ears.values()
        out['mean distance of the second ear from the first, % of the ear height'] = compare(a, b, EXAMPLES[name]['first tracing'])
    tiles = [{'glb': who, 'yaw': yaw, 'pitch': pitch, 'look': look} for who in boards for look, pitch in (('paint', 0), ('clay', 0)) for yaw in (0, 45, 90, 135, 180, 225, 270)]
    sheet = render({who: b['file'] for who, b in boards.items()}, tiles, columns=7, size=260)
    return name, out, {'checks': {who: b['check'] for who, b in boards.items()}, 'turned': sheet}


def compare(a, b, marks):
    """Both ways between two heads, on the points that stand out beside the head in the ear rows."""
    side = marks['side']
    k = np.ptp(a[:, 2]) / (side['back'][0] - side['nose'][0])  # units of the points per pixel
    top, low = (min(p[1] for p in side['outer']) - side['crown'][1]) * k, (max(p[1] for p in side['outer']) - side['crown'][1]) * k
    depth = [a[:, 2].max() - (p[0] - side['nose'][0]) * k for p in side['outer']]

    def ear(p):
        y = p[:, 1].max() - p[:, 1]
        return p[(p[:, 0] > 0) & (y > top) & (y < low) & (p[:, 2] > min(depth)) & (p[:, 2] < max(depth))]
    off = [cKDTree(q).query(ear(p))[0].mean() for p, q in ((a, b), (b, a))]
    return round(100 * float(np.mean(off)) / (low - top), 2)


def task(job):
    return sample(job) if job[0] in first.SAMPLES else character(job)


def run(folder=None):
    with tempfile.TemporaryDirectory(dir=Path.home()) as d:
        with Pool(4) as pool:
            done = pool.map(task, [(n, folder or d) for n in (*first.shape.CHARACTERS, *first.SAMPLES)], chunksize=1)
    return {n: b for n, _, b in done}, {n: r for n, r, _ in done}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--files', help='keep pictures, marks and GLB files here')
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.files)[1], indent=1, ensure_ascii=False) + '\n')
