"""Q2/e16: cut eye and mouth openings into the heads of Q2/e15 and score eyes and mouth on unused film frames.

    python researches/Q2/e16/run.py [--output FILE]

Three ways to cut the same drawn outlines, and the exported heads with openings next to the same heads with painted eyes. The
exported files are drawn by Three.js at the angles of film frames that were not used for shape or paint; the same small detector
then finds iris and mouth line in the drawn frame and in the rendered head. About three minutes on four cores.
"""
import argparse
import importlib.util
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import label

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / 'base/fit'), str(ROOT / 'base/qa'), str(ROOT / 'base/preview')]
spec = importlib.util.spec_from_file_location('chin_and_neck', HERE.parent / 'e15/run.py')
neck = importlib.util.module_from_spec(spec)
spec.loader.exec_module(neck)
sys.path.insert(0, str(HERE))  # worker processes import this file again as `run`, and other studies have a run.py too
from face_openings import Sheet, closed_curve, cut, lens, on_ink, open_head, within, write_glb  # noqa: E402
from glb_tiles import render  # noqa: E402
from mesh_report import mesh_report, read_glb  # noqa: E402

drawn, shape = neck.drawn, neck.shape
OUTLINES = json.loads((HERE / 'outlines.json').read_text())  # traced by hand on the front frame: x from the left of the crop, y from the crown
GRID = 72, 72
LOOPS = .009, .02
CUTS = 'remove triangles', 'cut, no loops', 'cut with loops'
FILES = 'painted eyes', 'openings'
WIDEST, SIZE, HALF = 50, 600, .36  # film frames up to this angle; tile size in pixels and half its width in heights


def make(name):
    """The head of e15 with neck: model, painted picture, film frames, slides, angles of the unused frames."""
    s0, r0, yaws = neck.colour.surface(name)
    outline, height = shape.outline_of(s0, r0), s0.height
    frames = drawn.sequence(name)[0]
    turn = np.degrees(np.unwrap(np.radians(yaws)))
    unused = [int(i) + 2 for i, a, b in zip(frames, turn, turn[1:]) if abs(b - a) < 25]
    unused = [(i, (float(np.interp(i, frames, turn)) + 180) % 360 - 180) for i in unused]
    unused = [(i, t) for i, t in unused if abs(t) < WIDEST]
    paint_at = drawn.VIDEOS[name]['colour']
    film = neck.pictures(name, {*frames.tolist(), *paint_at.values(), *(i for i, _ in unused)})

    def slide(i, t):
        return drawn.error(outline, film[i]['mask'][:height], name, t)[1]
    masks, slides = [film[i]['mask'] for i in frames], [slide(i, t) for i, t in zip(frames, yaws)]
    model, _ = neck.solve(neck.ARMS[2], masks, yaws, slides, s0.centre[2], height, neck.NECK[name], (drawn.EARS[name][0] - .01, drawn.EARS[name][1] + .01), drawn.NOSE[name], 'turn')
    slides = {t: slide(i, t) for t, i in paint_at.items()}
    picture = neck.painted(name, model, {t: film[i] for t, i in paint_at.items()}, slides)
    front = neck.upright(name, film[paint_at[0]])['rgb']
    return model, picture, front, slides[0], [(film[i]['rgb'], slide(i, t), i, t) for i, t in unused]


def traced(name, front, slide, height):
    q = {k: np.stack(neck.level(name, *np.array(v, float).T), 1) for k, v in OUTLINES[name].items()}
    eyes = {k: closed_curve(q[k], 36, (.002 * height) ** 2) + [slide, 0] for k in ('eye.R', 'eye.L')}
    return eyes, on_ink(front, q['mouth'], .014 * height) + [slide, 0]


# --- three ways to cut --------------------------------------------------------------------------

def thin(P, F):
    """Smallest angle of each triangle."""
    a = P[F]
    e = np.stack([np.linalg.norm(a[:, (k + 1) % 3] - a[:, k], axis=1) for k in range(3)])
    area = np.linalg.norm(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), axis=1)
    return np.degrees(np.arcsin(np.clip(area / np.max([e[0] * e[1], e[1] * e[2], e[2] * e[0]], 0), 0, 1)))


def off_line(ring, line):
    """Distance of the points and edge middles of an opening from the drawn outline."""
    p = np.vstack([ring, (ring + np.roll(ring, -1, 0)) / 2])
    a, b = line, np.roll(line, -1, 0)
    t = np.clip(((p[:, None] - a) * (b - a)).sum(2) / ((b - a) ** 2).sum(1), 0, 1)
    return np.linalg.norm(p[:, None] - a - t[..., None] * (b - a), axis=2).min(1)


def room_to_edit(P, F, rings):
    """How much an opening can be made larger, in %, before a triangle around it turns over in the front view."""
    middle = P[rings[0]][:, :2].mean(0)

    def turned(grow):
        q = P[:, :2].copy()
        for k, ring in enumerate(rings):
            q[ring] += (q[ring] - middle) * grow * (1 - k / len(rings))
        area = lambda p: np.cross(p[F[:, 1]] - p[F[:, 0]], p[F[:, 2]] - p[F[:, 0]])  # noqa: E731
        return (area(q) * area(P[:, :2]) <= 0).any()
    return next((k for k in range(1, 61) if turned(k / 100)), 61) - 1


def cuts(model, eyes, mouth):
    height = model.height
    grid = model.mesh(*GRID)[0]
    sheet, lines, out = Sheet(grid), {**eyes, 'mouth': lens(mouth, .0035 * height, 24)}, {}
    for arm in CUTS:
        if arm == CUTS[0]:
            P = grid.reshape(-1, 3)
            k = np.arange(len(P)).reshape(GRID)
            a, b, c, d = k[:-1], k[1:], np.roll(k, -1, 1)[1:], np.roll(k, -1, 1)[:-1]
            F = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
            F = F[P[F][:, :, 2].min(1) > model.s.centre[2]]
            rings = {}
            for name, line in lines.items():
                gone = within(line, P[F].mean(1)[:, :2])
                if not gone.any():
                    rings[name] = None
                    continue
                sides = [(t[i], t[(i + 1) % 3]) for t in F[gone] for i in range(3)]
                after = {a: b for a, b in sides if (b, a) not in set(sides)}
                loop = [next(iter(after))]
                while len(loop) <= len(after) and after[loop[-1]] != loop[0]:
                    loop.append(after[loop[-1]])
                rings[name], F = [np.array(loop)], F[~gone]
        else:
            place, old, new, rings = cut(sheet, lines, LOOPS if arm == CUTS[2] else (), height)
            P = sheet.at(place)
            P[:grid.shape[0] * grid.shape[1]] = grid.reshape(-1, 3)
            F = np.vstack([old, new])
        whole = {k: r for k, r in rings.items() if r is not None}
        ids = np.unique(np.concatenate([np.concatenate(r) for r in whole.values()]))
        near = F[np.isin(F, ids).any(1)]
        off = np.concatenate([off_line(P[r[0]][:, :2], lines[k]) for k, r in whole.items()]) * 100 / height
        out[arm] = {'openings made': len(whole), 'edge off the drawn line, mean': round(float(off.mean()), 2), 'largest': round(float(off.max()), 2),
                    'thinnest 5% of triangles, degrees': round(float(np.percentile(thin(P, near), 5)), 1),
                    'eye can grow by, %': int(min(room_to_edit(P, near, whole[k]) for k in eyes)),
                    'triangles around the openings': len(near)}
    return out


# --- score on film frames ---------------------------------------------------------------------------

IRIS = {'Pilot': lambda r, g, b: b - r > 45, 'Manju': lambda r, g, b: (r - g > 95) & (r - b > 40), 'Willow': lambda r, g, b: (b - r > 14) & (r < 190)}


def tile(rgb, slide, height):
    """The part of a film frame that the rendered tile shows."""
    scale, n = SIZE / (2 * HALF * height), 1400
    big = np.full((2 * n, 2 * n, 3), 255, np.uint8)
    x = n + int(round(slide))
    big[n // 2:n // 2 + len(rgb), x:x + rgb.shape[1]] = rgb
    corner = np.array([n - HALF * height, n // 2 + (.68 - HALF) * height])
    return np.asarray(Image.fromarray(big).transform((SIZE, SIZE), Image.AFFINE, (1 / scale, 0, corner[0], 0, 1 / scale, corner[1]), Image.BICUBIC))


def irises(im, name):
    """Up to two iris blobs, from left to right: middle x, y, width, height in % of the head height."""
    r, g, b = im.astype(int).transpose(2, 0, 1)
    mask = IRIS[name](r, g, b)
    mask[:int(.2 * SIZE)] = mask[int(.6 * SIZE):] = False
    ids, n = label(mask, np.ones((3, 3)))
    found = []
    for k in range(1, n + 1):
        y, x = np.nonzero(ids == k)
        if len(x) > (.018 / (2 * HALF) * SIZE) ** 2 * 2 and x.min() > 1 and x.max() < SIZE - 2:
            (x0, x1), (y0, y1) = np.percentile(x, (1, 99)), np.percentile(y, (1, 99))
            found.append((len(x), np.array([(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0]) * 200 * HALF / SIZE))
    found = sorted(found, key=lambda f: -f[0])[:2]
    return sorted((f for _, f in found), key=lambda f: f[0])


def mouth_line(im, at):
    """Middle and width of the dark line within 7% of the height from the expected place and 2.5% above and below it."""
    k = SIZE / (2 * HALF)
    x, y = at * k
    x0, x1, y0, y1 = [int(max(v, 0)) for v in (x - .07 * k, x + .07 * k, y - .025 * k, y + .025 * k)]
    grey = im[y0:y1, x0:x1].astype(float).mean(2)
    if grey.size == 0:
        return None
    dark = np.median(grey) - grey > 28
    ids, n = label(dark, np.ones((3, 3)))
    keep = [i for i in range(1, n + 1) if (ids == i).sum() > 12 and np.ptp(np.nonzero(ids == i)[1]) > .008 * k]
    if not keep:
        return None
    yy, xx = np.nonzero(np.isin(ids, keep))
    return np.array([(xx.min() + xx.max()) / 2 + x0, np.median(yy) + y0, np.ptp(xx)]) * 200 * HALF / SIZE


def score(name, height, film, tiles, mouth3):
    """Differences between film and rendered tiles: {measure: mean over frames}."""
    rows = {'iris place': [], 'iris width': [], 'iris height': [], 'mouth place': [], 'mouth width': []}
    for (rgb, slide, _, yaw), mine in zip(film, tiles):
        real, a = tile(rgb, slide, height), np.radians(yaw)
        x, y, z = mouth3
        at = np.array([x * np.cos(a) - z * np.sin(a), y]) / height + [HALF, HALF - .68]
        e, f = irises(real, name), irises(mine, name)
        if len(e) != len(f) or not e:  # one of them shows a second eye at the border: compare the nearest pair
            pairs = [min(((p, q) for p in e for q in f), key=lambda t: abs(t[0][0] - t[1][0]))] if e and f else []
        else:
            pairs = list(zip(e, f))
        for p, q in pairs:
            rows['iris place'].append(np.hypot(*(p - q)[:2]))
            rows['iris width'].append(abs(p - q)[2])
            rows['iris height'].append(abs(p - q)[3])
        p, q = mouth_line(real, at), mouth_line(mine, at)
        if p is not None and q is not None:
            rows['mouth place'].append(np.hypot(*(p - q)[:2]))
            rows['mouth width'].append(abs(p - q)[2])
    return {k: round(float(np.mean(v)), 2) for k, v in rows.items()} | {'irises': len(rows['iris place']), 'mouths': len(rows['mouth place'])}


def character(name):
    model, picture, front, slide, film = make(name)
    height, depth = model.height, model.s.centre[2]
    eyes, mouth = traced(name, front, slide, height)
    folder = HERE / 'heads'
    folder.mkdir(exist_ok=True)
    files = {FILES[0]: folder / f'{name}, painted eyes.glb', FILES[1]: folder / f'{name}.glb'}
    neck.export(model, files[FILES[0]], picture)
    grid = model.mesh(*GRID)[0]
    parts, _ = open_head(grid, height, eyes, mouth, front, slide, lambda row, turn: model.texture_place(row, turn, GRID[0], neck.PAINTED))
    write_glb(files[FILES[1]], parts, height, depth, picture)
    sheet = Sheet(grid)
    middle = sheet.at(sheet.find(mouth))[len(mouth) // 2]
    read = read_glb(files[FILES[1]])
    report = {part.split('/')[0]: mesh_report(*q) for part, q in read.items()}
    shift = np.cumsum([0] + [len(v) for v, _ in read.values()])
    together = mesh_report(np.vstack([v for v, _ in read.values()]), np.vstack([f + s for (_, f), s in zip(read.values(), shift)]))
    checks = {'parts': list(report), 'triangles': sum(r['triangles'] for r in report.values()), 'crossings': together['selfCrossings'],
              'wrongly turned edges': sum(r['wronglyTurnedEdges'] for r in report.values()), 'folds': sum(r['folds'] for r in report.values()),
              'zero-area triangles': sum(r['zeroArea'] for r in report.values()), 'open edges of the head': report['head']['openEdges'], 'expected': 36 + 36 + 24}
    tiles = [{'glb': arm, 'yaw': t, 'pitch': 0, 'at': [0, -.68, -depth / height], 'half': HALF} for arm in files for *_, t in film]
    wide = 6
    seen = np.asarray(render(files, tiles, columns=wide, size=SIZE))
    seen = [seen[i // wide * SIZE:(i // wide + 1) * SIZE, i % wide * SIZE:(i % wide + 1) * SIZE] for i in range(len(tiles))]
    result, pictures = {}, {'film': [tile(rgb, s, height) for rgb, s, *_ in film]}
    for k, arm in enumerate(files):
        mine = seen[k * len(film):(k + 1) * len(film)]
        result[arm], pictures[arm] = score(name, height, film, mine, middle), mine
    return name, {'cuts': cuts(model, eyes, mouth), 'file': checks, 'frames': len(film), 'film score': result}, files, pictures


def run():
    with Pool(3) as pool:
        done = pool.map(character, ('Pilot', 'Manju', 'Willow'))
    return {n: {'files': f, 'pictures': p} for n, _, f, p in done}, {n: r for n, r, *_ in done}


if __name__ == '__main__':
    args = argparse.ArgumentParser()
    args.add_argument('--output', type=Path)
    args = args.parse_args()
    result = run()[1]
    text = json.dumps(result, indent=1, ensure_ascii=False) + '\n'
    args.output.write_text(text) if args.output else print(text)
