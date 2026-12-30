"""Can a head computed from a film blink and open its mouth without tearing, crossing itself or showing the eye when it is closed?

    python researches/Q4/e13/run.py [--output FILE]

The five heads of Q2/e17 (built from its notes if they are not there yet), base/fit/face_motion.py with its standard amounts; only
Pilot gets --lid .035, because the brow is close to the eye. Three ways of moving the same points are compared:
`straight` up and down, `sliding` over the face, and `sliding, pushed apart` (the tool). The tool was developed on Pilot, Manju
and Willow; Seed-san and pixiv sample were tried afterwards and showed one more fault, a spur on the chin, which was then repaired.
So no head here is an untouched test. Q4/e2 and Q4/e3 hold the drawn Pilot references. About 6 to 10 minutes on four cores.
"""
import argparse
import importlib.util
import json
import os
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT / 'base/fit'), str(ROOT / 'base/preview')]
import face_motion as fm  # noqa: E402
from glb_tiles import render  # noqa: E402

HEADS = ROOT / 'researches/Q2/e17/heads'
NAMES = ('Pilot', 'Manju', 'Willow', 'Seed-san', 'pixiv sample')
LID = {'Pilot': .035}
WAYS = ('straight', 'sliding', 'sliding, pushed apart')
CLOSED = {'blink.R': 1, 'blink.L': 1}
VIEWS = {'front': (0, 0), '45 degrees': (45, 0), '90 degrees': (90, 0), 'from below': (0, -30), 'from above': (0, 30)}
OUT = Path(tempfile.gettempdir()) / f'face-motion-{os.getuid()}'


def head(name):
    path = HEADS / f'{name}.glb'
    if not path.exists():
        spec = importlib.util.spec_from_file_location('film_heads', HEADS.parent / 'run.py')
        films = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(films)
        films.one((name, 0))
    return path


def amounts(name, **more):
    return fm.Amounts(**({'lid': LID[name]} if name in LID else {}), **more)


def moving(name, way):
    """The head with shape keys, made in one of the three ways."""
    path = OUT / f'{name}, {way}.glb'
    push = fm.calm
    if way != WAYS[2]:
        fm.calm = lambda flat, triangles, move, fixed, front: move
    try:
        fm.make(head(name), path, amounts(name, follow=way != 'straight'), clip=way == WAYS[2])
    finally:
        fm.calm = push
    return path


def summary(rows):
    bad = [r for r in rows if r['crossings'] > 0 or r['folds'] > 0]
    return {'steps with new crossings or folds, of 20': len(bad), 'first at': bad[0]['at'] if bad else None,
            'most new crossings': max(0, max(r['crossings'] for r in rows)), 'most new folds': max(0, max(r['folds'] for r in rows))}


def check(job):
    name, way, test = job
    return name, way, test, summary(fm.steps(OUT / f'{name}, {way}.glb', fm.TESTS[test]))


def further(job):
    """More motion than the standard: does the tool still hold?"""
    name, what, value = job
    path = OUT / f'{name}, {what} {value}.glb'
    fm.make(head(name), path, amounts(name, **{what: value}, **({'mouth': .15} if what == 'room' else {})))
    rows = fm.steps(path, fm.TESTS['blink' if what == 'meet' else 'mouth'], 6)
    path.unlink()
    return name, what, value, max(r['crossings'] for r in rows) <= 0 and max(r['folds'] for r in rows) <= 0


def same_at_rest(name):
    from posed_glb import PosedGLB, join
    a, b = (join(PosedGLB(p).parts())[:2] for p in (head(name), OUT / f'{name}, {WAYS[2]}.glb'))
    return bool(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]))


def seen(name):
    """Eye that shows when the lids are closed, in % of what shows with open eyes; size of the open mouth in % of the head."""
    files = {w: OUT / f'{name}, {w}.glb' for w in (WAYS[0], WAYS[2])}
    size, half = 500, .5
    tiles = [{'glb': w, 'yaw': y, 'pitch': p, 'at': [0, -.62, 0], 'half': half, 'look': 'parts', 'morphs': m}
             for w in files for y, p in VIEWS.values() for m in ({}, CLOSED)]
    tiles.append({'glb': WAYS[2], 'yaw': 0, 'pitch': 0, 'at': [0, -.62, 0], 'half': half, 'look': 'parts', 'morphs': {'mouth.open': 1}})
    sheet = np.asarray(render(files, tiles, 7, size)).astype(int)

    def tile(k):
        return sheet[k // 7 * size:, k % 7 * size:][:size, :size]

    def red(k):
        t = tile(k)
        return int(((t[..., 0] > 128) & (t[..., 1] < 100) & (t[..., 2] < 100)).sum())
    eyes = {w: {v: round(100 * red(2 * (i * len(VIEWS) + j) + 1) / max(red(2 * (i * len(VIEWS) + j)), 1), 1) for j, v in enumerate(VIEWS)} for i, w in enumerate(files)}
    t = tile(len(tiles) - 1)
    y, x = np.nonzero((t[..., 1] > 128) & (t[..., 0] < 100) & (t[..., 2] < 100))
    return eyes, {'height': round(float(np.ptp(y) + 1) * 200 * half / size, 1), 'width': round(float(np.ptp(x) + 1) * 200 * half / size, 1)}


def main():
    OUT.mkdir(exist_ok=True)
    with Pool(4) as pool:
        pool.map(head, NAMES)
        pool.starmap(moving, [(n, w) for n in NAMES for w in WAYS])
        jobs = pool.map_async(check, [(n, w, t) for n in NAMES for w in WAYS for t in fm.TESTS], 1)
        more = pool.map_async(further, [(n, k, v) for n in NAMES for k, v in (('meet', 0.), ('meet', .3), ('room', .35), ('room', .65), ('room', .8))], 1)
        result = {n: {'same at rest': same_at_rest(n), 'motion': {w: {} for w in WAYS}} for n in NAMES}
        for n in NAMES:
            result[n]['eye still seen when closed, %'], result[n]['open mouth, % of the head'] = seen(n)
        for n, w, t, r in jobs.get():
            result[n]['motion'][w][t] = r
        for n, k, v, ok in more.get():
            result[n].setdefault('other amounts without crossings or folds', {})[f'{k} {v}'] = ok
    return result


def pictures(name, turn=0, look='paint'):
    """Rest, half closed, closed, half open, open."""
    states = [{}, {k: .5 for k in CLOSED}, CLOSED, {'mouth.open': .5}, {'mouth.open': 1}]
    return render({'x': OUT / f'{name}, {WAYS[2]}.glb'}, [{'glb': 'x', 'yaw': turn, 'pitch': 0, 'at': [0, -.72, 0], 'half': .38, 'look': look, 'morphs': m} for m in states], 5, 320)


def ways(name, morphs, at, half, turn=0, look='paint'):
    """The same motion made in the three ways, side by side."""
    files = {w: OUT / f'{name}, {w}.glb' for w in WAYS}
    return render(files, [{'glb': w, 'yaw': turn, 'pitch': 0, 'at': at, 'half': half, 'look': look, 'morphs': morphs} for w in WAYS], 3, 480)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    text = json.dumps(main(), indent=1, ensure_ascii=False)
    print(text)
    if args.output:
        args.output.write_text(text + '\n')
